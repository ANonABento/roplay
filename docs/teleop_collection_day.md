# Teleop collection day: operator's checklist

For the first learned task, `close_box` (close the lid of the burger clamshell). Written 2026-12-09, before any
teleop episode exists: the times below are estimates from the twin's scripted stand-in, not from a person.
Background and the numbers' sources: `docs/research/skill_factory_runner.md`, section "Teleop route".

## Before the day (blocking)

- [ ] **A way to teleoperate the G2's arms and record it.** Since 12-09 (branch teleop-capture) it exists for
      the TWIN: a headset's browser page -> our IK -> the guard and the caps -> the arm, with a recorder that
      writes `roplay_teleop/1` (`roplay/teleop/`, operator's sheet: `docs/teleop_headset_run_sheet.md`). For the
      real robot the sheet's "Before the real robot" list is still open. What that list comes from:
  - the leader device (a VR headset the chosen stack supports) and the software that turns it into arm commands;
  - a recorder that writes one folder per episode in `roplay_teleop/1` (`roplay/factory/teleop/recording.py`):
    joint positions and commands at 100 Hz, the three colour cameras at 30 Hz, every sample with its own
    timestamp on one clock, the gripper commands, and the operator's ok / not ok.
- [ ] The teleop commands are **clamped to the robot's caps before they are sent** (0.3 rad/s per joint, the
      0.25 m/s link limit, the safe joint ranges). The validator rejects an episode that asks for more; it cannot
      fix one.
- [ ] One test episode recorded and run through `python scripts/factory/teleop_check.py <folder>`: it must pass,
      and its camera lag line must read under 50 ms. If the cameras are stamped when a frame arrives rather than
      when it was taken, fix the stamps first (a constant offset in the recorder), not the limit.
- [ ] Props: at least 5 boxes of the one model the demo will use (they wear out at the crease), the demo table.
- [ ] Two people: the operator, and one at the e-stop who also resets the box.

## Setup on the day (about 20 min)

1. Robot at the demo table in its demo crouch, as for demo 1. Same head pose for every episode.
2. Lighting as the demo will have it. Nothing on the table but the box (add clutter only in the last quarter).
3. Start pose: the recorder starts every episode from the same arm pose (the demo crouch).
4. Record 3 practice episodes, run `teleop_check.py`, read every warning.

## What one episode is

- Start recording, wait about half a second, close the lid in one continuous motion, lift the hand clear, wait
  half a second, stop recording. Mark **ok** only if the lid is fully shut and the box did not slide more than
  2 cm; otherwise mark **not ok** (kept, not trained on). Discard nothing by hand: the checker decides.
- Expected length: 20-45 s (the scripted stand-in under the 0.3 rad/s cap: 30-43 s).
- One way of doing it. Pick one stroke (closed gripper, push the lid over its hinge from the robot's side) and
  use it every time. Two different strategies for the same picture teach the average of both.
- No pauses. Do not stop to think mid-way: a pause over 2 s rejects the episode.

## How many, and what to vary

- **Collect 100, to end with at least 80 good ones** (the job's `human_demos_wanted`). Published single-task
  fine-tunes of open / close tasks got 84-88 % from 50 demos; RLDX's own report used 40-108 per task.
- **At least 20 layouts, 4-5 episodes each.** A layout = where the box stands, how it is turned, how far the lid is
  open. Bump the layout number in the recorder every time the box is moved; whole layouts are held out for the
  gate, so the number must be honest.
- Cover, across layouts: the box anywhere in a 20 x 15 cm area in front of the right arm; turned up to 30 deg
  either way; the lid from just past upright to lying nearly flat; in the last quarter, one or two other items
  on the table.
- Keep fixed: the robot's stance and head, the table, the box model, the arm used (right), the stroke.

## What the checker rejects (run it after every 10 episodes)

    python scripts/factory/teleop_check.py <today's folder>

| it says | what happened | what to do |
|---|---|---|
| verdict | ok / not ok was not marked | mark it at the end of every episode |
| cameras | a camera stream is missing | restart the recorder; all three are needed |
| ... timing / drops | a stream slower than 30 Hz, a hole over 100 ms, or over 1 % of samples lost | check the link and the disk; record again |
| ... sync | camera timestamps more than 50 ms off the joints | fix the recorder's stamps, not the limit |
| command lag | the measured joints do not trail the commands by 0-230 ms | commands and states are swapped or on two clocks |
| speed | a joint over 0.3 rad/s (+5 %) | the clamp is not on; fix before going on |
| range / grippers | a command outside the safe ranges | same |
| idle | a pause over 2 s, or over 30 % of the episode idle | redo; keep moving |
| length | under 3 s or over 90 s of motion | redo |
| joints stale | readings frozen while the arm was commanded | the state reader hung; restart |

Still time at both ends is cut automatically (half a second is kept). Keep that half second before the first
move: the cameras are timed against the joints where the arm starts from rest, and without it the check can only
say "camera lag not measurable" (a note, not a rejection). That note is normal for the wrist camera of an arm
that does not move: a wrist camera is timed by its own arm.

## How long it takes

- Per episode: about 35 s of motion + 15 s to reset the box and mark it = under a minute.
- 100 episodes on 20-25 layouts: about 1.5 h of collecting, 20 min of setup, checks and breaks: **plan 2.5-3 h.**
- Not measured: a person's pace through a headset at this speed cap, and the checker's time on full-size
  wrist-camera video (the twin's small frames take about 5 s an episode).

## After the day

    python scripts/factory/job.py new scripts/factory/example_teleop_close_box.json --id close_box_v1
    cp -R <the day's folder> ~/roplay_data/factory/close_box_v1/stages/04_teacher/demos/
    python scripts/factory/job.py run close_box_v1

The job checks every recording, writes the training set and stops with the command for the GPU desktop (also in
`stages/05_student/train.sh`). If it stops at the teacher instead, it says how many more good episodes or layouts
it needs and why the rest were rejected (`stages/04_teacher/intake_report.json`).
