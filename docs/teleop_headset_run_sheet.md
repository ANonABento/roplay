# Teleop with a headset: the operator's run sheet

Written 2026-12-09 on branch `teleop-capture`. **No headset has been used with this yet.** Everything below ran
in the twin with a scripted hand and with a synthetic client that speaks the headset page's protocol; the steps
on the Quest and the Pico are what their browsers are documented to do, not something tried here. The first
session is on the TWIN: it needs no robot and cannot move one.

Code: `roplay/teleop/`. Choices and measurements: `docs/research/skill_factory_runner.md`, section "Teleop
capture". What an episode must look like and how many: `docs/teleop_collection_day.md`.

## What you hold

| control | does |
|---|---|
| right grip (squeeze), **held** | the clutch: the arm follows your right hand only while it is held. Let go: the arm brakes and stays. Squeeze again anywhere: it carries on from there (your hand's new place is the new zero) |
| right trigger | the gripper: one press closes it, the next opens it (`--gripper hold`: closed while held) |
| right A / right B | start / stop an episode |
| left X / left Y | mark the episode ok / not ok (also stops it) |
| left stick click | next layout number (press it whenever the box was moved) |

The direction you face when you squeeze the clutch is "forward" for the arm (your head's heading at that moment).
Standing behind or beside the robot looking the way it looks: nothing to set. Facing it: `--facing-deg 180`.
The arm is slow on purpose (0.3 rad/s per joint, 0.25 m/s for any point of it): move your hand slowly and let the
gripper catch up. If it stops following, let go of the clutch and take it again.

The panel in the headset (and the page on a desktop) shows the state, the layout number, the speed against the
cap, and `HELD: <why>` when the arm is being held (the stream went stale, the guard refused a command, the scene
was reset): release the clutch once to clear it.

## One-time setup on the Mac

    cd ~/roplay                      # the checkout with branch teleop-capture
    scripts/teleop/make_cert.sh      # a 30-day certificate for this Mac's address, in ~/roplay_data/teleop/tls/

WebXR only runs on a secure page. The certificate is self-signed, so each headset's browser asks once whether
to trust it. The Mac and the headset must be on the same Wi-Fi, and the Mac's firewall must let Python accept
connections on port 8443 (macOS asks the first time).

## First session: drive the twin arm (no robot)

1. On the Mac:

       .venv/bin/python scripts/teleop/teleop_session.py --source webxr \
           --cert ~/roplay_data/teleop/tls/cert.pem --key ~/roplay_data/teleop/tls/key.pem \
           --out ~/roplay_data/teleop/close_box_twin

   It prints the address to open (`https://<this Mac>:8443/`) and waits. To watch the twin in a window on the
   Mac as well, start it with `.venv/bin/mjpython` instead of `python` and add `--viewer` (it follows the first
   layout only; the flag was not tried, no window can be opened from the session that wrote this).
2. **Quest:** put it on, open **Browser**, type the address. On the warning page: **Advanced -> Proceed**.
   The page says `IDLE layout 0`. Press **Enter (passthrough)** (or **Enter (VR)**) and allow the prompt.
   **Pico:** the same in **PICO Browser**. If it offers only **Enter (VR)**, that is fine: the panel in front of
   you shows the twin's head camera.
3. Check the link first: the status line shows `link N ms`. Under 20 ms is good.
4. Practice without recording: hold the right grip and move your hand 10 cm forward, back, up, down. The twin's
   gripper should move the same way. Let go mid-move: it stops. Take the headset off for a second with the grip
   held (tracking is lost): the panel must say `HELD: the pose stream went stale`.
5. One episode: press the trigger once (gripper closed), then **A**; wait half a second; clutch and push the lid
   shut from the robot's side in one go; lift clear; let go; wait half a second; **B**; then **X** (ok) or
   **Y** (not ok). The terminal prints what was written and what the twin's own check says. The twin then
   builds the scene again (about 2 s) and holds the arm until the clutch was released once.
6. Left stick click moves on to the next layout (the box stands elsewhere). Record 3-5 episodes.
7. Ctrl-C on the Mac ends the session and prints its numbers (top speeds against the caps, latency, how often
   the arm was held). Then:

       .venv/bin/python scripts/factory/teleop_check.py ~/roplay_data/teleop/close_box_twin

   Read every line. See "Known false alarm" below before believing a `... sync` rejection.

No headset at hand: the same page in a desktop browser has **Desk mode** (drag = hand forward / sideways,
wheel = up / down, hold Space = clutch, G = trigger, buttons for start / stop / ok / not ok). Start the session
with `--plain-http` instead of the certificate and open `http://localhost:8443/`.

### If the headset's browser refuses

- "This page is not in a secure context": the address was opened as `http://`, or the warning was not accepted.
- The page loads but stays "not connected": the certificate was accepted for a different address than the one
  typed (make the certificate for the address you type: `make_cert.sh <address>`), or the firewall blocks 8443.
- The cable route, no certificate (needs developer mode on the headset and `adb` on the Mac,
  `brew install android-platform-tools`; neither is set up on this Mac): plug the headset in, then

      adb reverse tcp:8443 tcp:8443
      .venv/bin/python scripts/teleop/teleop_session.py --source webxr --plain-http --host 127.0.0.1 --out <folder>

  and open `http://localhost:8443/` in the headset: `localhost` is a secure context without a certificate.
  Developer mode: Quest, in the Meta Horizon phone app (Devices -> Headset settings -> Developer mode);
  Pico, Settings -> General -> About -> tap the software version until Developer appears, then USB debugging.

### Known false alarm in the checker

`teleop_check.py` compares image motion with joint motion to find late camera stamps (limit 50 ms). In the twin
the stamps are exact, and it still read -40 to -110 ms on episodes where the lid swings shut (the lid moves in
the image ahead of the arm) and +60 ms once on the left wrist camera. An episode where only the arm moves read
+20 ms. So a `head_color sync` rejection of an otherwise clean twin episode is this, not the recorder. It needs
a decision by whoever owns the intake before real episodes are judged by it (research doc, "Teleop capture").

## Before the real robot (sign-off list)

Nothing here was run on the robot or the Thor. `--robot real` refuses and prints this list.

Must exist first (code, none of it in an off-limits file):
1. **A real rig** (`roplay/teleop/rig.py`, next to `TwinRig`): `RealG2(gdk.Robot(), scene)` on the Thor with the
   dead-man armed from the console, the scene from a fresh look with the box in it (so the IK keeps the arm off
   the table and may touch only the box), `reset` = `move_joints` back to the demo crouch, no automatic verdict.
2. **`RealG2.camera_frame`** (`roplay/runtime/g2/real_g2.py`; today it raises "comes with A2") for `head_color`,
   `left_wrist_color`, `right_wrist_color`: GDK `Camera.get_latest_image(kHeadColor / kHandLeftColor /
   kHandRightColor)`, the frame's `timestamp_ns` as its stamp. `RobotCameras` then records it unchanged. The
   reads must run in their own thread (three cameras at 30 Hz, the wrists 1280x1056, cannot sit inside a 10 ms
   servo tick) and shrink frames at capture (`RobotCameras(size=)`).
3. **One clock.** The recorder stamps joints with `robot.now()` (the Thor's monotonic clock at read time) and
   would stamp cameras with the GDK's `timestamp_ns`. Either the joint stream takes the GDK joint state's own
   stamp too, or the offset between the two clocks is measured once per session. Whether `timestamp_ns` is the
   capture time is unknown; the checker's camera test is meant to catch it and is itself unreliable (above).
4. **One joint read per tick.** `RawRecorder.tick` asks the robot four times (positions, commands, two
   grippers); on `RealG2` each is a GDK call. It needs one `get_joint_states` snapshot per tick.
5. **Where it runs.** The session (page server, IK, recorder) belongs on the Thor next to `RealG2`; the headset
   must reach the Thor's address, with a certificate made for it.

Must be measured or shown, in this order:
- [ ] A first session in the twin with each headset (above), including the stale-stream hold.
- [ ] The tick's cost on the Thor: here the chain (read, IK, limits) took 0.5 ms median, 0.7 ms p99, 12.5 ms
      worst on the Mac; the robot's motor layer stops the arm after a 15 ms gap. Run the scripted session on the
      Thor against the twin and read `pose_to_command_ms`.
- [ ] Link latency over the real Wi-Fi (`link N ms` on the panel; `sample_age_ms` in the session's numbers).
- [ ] The watchdog with the real headset: headset off, Wi-Fi off, browser closed. Each must hold the arm within
      0.15 s + braking.
- [ ] The caps: all 0.3 rad/s and 0.25 m/s (the controller stays at these even if `ROPLAY_OPERATOR_ONLY=1` is
      set; do not set it). A 30 s free-air drive on the robot with the e-stop person ready, then read the
      receipt's top speeds.
- [ ] Who holds the dead-man. The headset's clutch is NOT the motion gate's dead-man: the console page arms it
      and a second person holds the e-stop, as for every real run. STOP / PAUSE on the console act on the
      teleop stream like on any other (PAUSE holds; on RESUME the clutch must be re-taken).
- [ ] Pressing on a real box: the arm has no force limit (the contact watch only logs). The first real lid
      push is done slowly, by someone who has done it in the twin.

Off-limits files: none of the five (`orchestrator/tools.py`, `sim/skills.py`, `runtime/g2/rehearsed.py`,
`runtime/g2/motion_gate.py`, `robot/safety.py`) needs an edit. Teleop goes PoseSource -> controller -> the skill
guard -> `RealG2.servo`; it uses `motion_gate` and `safety` as they are and does not pass through the
orchestrator or the rehearsal. If the headset's clutch were ever to count as the gate's dead-man, that would be
a change to `motion_gate.py` (a new heartbeat source); it is not needed and not proposed.
