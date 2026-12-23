# Operator console: design brief

What the console must show and do, for generating looks (text-to-image) before it is built.
The look is open (anime / VRChat style); the content and the safety rules below are not.

## Where things run

- **Laptop renders everything**: the page, video decoding, the 3D robot view, charts. It is a
  local web app on the Mac.
- **The robot only serves data**: a small console server on the Thor sends state and events
  (WebSocket), camera streams (hardware H.264, or low-res MJPEG to start) and takes commands.
  It listens on 127.0.0.1 only; the laptop reaches it through an SSH tunnel (`ssh -L`), so nothing
  is open on the network and the link is encrypted.
- **Safety lives on the robot, not in the page**: every motion loop checks one shared motion
  gate each tick. The page, the voice "stop" and a lost link all just set that gate.

## Layout

One page, a bento grid of modular panes (drag, resize, hide; saved per laptop). Big touch-sized
controls; logs are there but tucked away. Two densities: **demo** (big controls, few panes) and
**engineer** (all panes, logs open), toggled from the top bar.

### 1. Safety bar (fixed, always visible, top or left edge, never covered)
- **PAUSE** (amber, large): hold the current pose; resumable.
- **STOP** (red, largest): halt everything; motion stays off until **RE-ARM**.
- **RE-ARM / RESUME** (green, smaller, needs a press-and-hold of about 1 s).
- Motion state badge: IDLE / MOVING / PAUSED / STOPPED.
- Link heartbeat: a pulsing dot plus round-trip ms; turns red as "LINK LOST, robot paused".
- Physical E-stop state (button and pedal), read from the robot.
- Keyboard: **Space = STOP**, P = pause.
- When paused or stopped, the whole page gets a tinted frame (amber or red) so it's obvious at a
  glance.

### 2. Cameras (one pane per camera, or tabbed)
- Head RGB (depth overlay toggle), left wrist, right wrist.
- Small overlays: fps, latency, detected items (later).

### 3. Robot view
- 3D model of the G2 posed from live joint states, rendered on the laptop; base trail from
  odometry; the planned target ghosted when a skill runs.

### 4. Conversation
- A chat thread: customer bubbles on one side, robot on the other, with the persona's avatar.
- The live partial transcript is typed into a "listening…" bubble as you speak.
- Tags on bubbles: `re-checked`, `ignored: echo`, `backchannel`, `barge-in`, `cut off at "…"`.
- Per-turn latency chip (end of speech → first robot audio); click a bubble to replay its audio.

### 5. Voice meters
- Mic level, speech probability, echo floor; a "robot speaking" bar.
- A scrolling timeline of the last ~30 s: who spoke when, barge-ins as markers.

### 6. Session setup
- Persona cards with a portrait and a voice sample play button (rookie, burnout, hothead,
  synthetic).
- Role picker (fast-food counter, …).
- Word lists as chips grouped by layer (core / role / persona / task); add or remove a chip; the
  chip count shows words in the list.
- Volume slider; start/stop the voice loop; brain (LLM / echo test).

### 7. Robot status
- Health summary (OK / list of errors), per-arm errors and brakes.
- Services: LLM, TTS, voice front-end (board), each up/down with a restart button.
- Thor GPU / CPU / temperature; voice board CPU; disk.

### 8. Logs (drawer or pane)
- Filter chips: voice, board, tts, motion, errors; search; pause scrolling; copy.

## States worth drawing

1. Normal demo: conversation and cameras big, safety bar, status small.
2. Engineer view: all panes, logs open.
3. PAUSED (amber frame) and STOPPED (red frame, RE-ARM highlighted).
4. LINK LOST: red banner "Robot paused: no heartbeat for 0.5 s".

## Prompt template (text-to-image)

> UI mockup of a robot operator dashboard, [STYLE: anime / VRChat aesthetic, soft pastel neon,
> rounded glassy panels], dark background, bento-box grid of modular panels. A fixed safety bar
> across the top with a huge red STOP button, an amber PAUSE button, a small green RE-ARM button,
> a status badge reading "MOVING" and a pulsing green link indicator. Panels: three live camera
> feeds of a fast-food counter; a 3D view of a humanoid robot; a chat thread between a customer
> and the robot with a cute character avatar; audio level meters and a speech timeline; persona
> cards with character portraits; small system status tiles; a collapsible log drawer. Clean,
> readable, large touch-friendly controls, 16:10 laptop screen, flat UI, no real brand names.

Variants: replace the status with "PAUSED" and an amber screen frame, or "STOPPED" with a red
frame, or add a red "LINK LOST" banner.
