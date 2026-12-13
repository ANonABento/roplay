# Picks notice a vendor trip; the payload follows the hand (12-13)

Branch `pick-trip` (from g2-runtime d3e4735). Nothing touched a robot: code, tests and the twin only.

User decision 12-13: the vendor's (AgiBot's) contact detection is switched on at robot bring-up, so it guards our
pick-and-place motions too. Two changes:
1. picks notice a trip;
2. the vendor payload is set to the item's estimated weight during the carry.

## 1. A trip stops the pick

**Before.** Only a gesture play read the vendor's motion control (`gesture_player.play`: `vendor_safety.TripWatch`
every tick → `ContactTrip` → our gate latched to STOP). A pick streamed on: the vendor had stopped the arm, but the
plan went on to its next step. That next step might be opening the hand over the table.

**Now.** The same TripWatch and the same `ContactTrip` (moved to `vendor_safety.py`, now a `SafetyViolation`) cover
the pick path. `RealG2` owns a `pick_guard.PickGuard`:
- **Pick span.** A pick, a drop, a put-back or a way home is a span (spans nest):
  - `RehearsedSkills.pick` / `discard` / `place` (the voice path);
  - `rehearse.run_pick_place` (pick_place `--real`);
  - `rehearse.recover`.
  The outermost span takes a TripWatch at its start. It refuses to start while the motion control is already in
  error or STOP.
- **When it is read.** The watch is read on every `RealG2.servo` tick, before every gripper command, and on every
  tick that a PAUSE holds. This covers every pick phase: reach, grasp, lift, carry, drop, return.
- **A trip.**
  - Our gate is latched to STOP and the arm is let go, as after a gesture's trip.
  - The robot log records `contact_trip`, and the receipt carries `contact_trip` (its `ok` is false).
  - The line says `[real] TRIPPED at <phase>`. The exception says `tripped at <phase> (<activity>): <vendor reading>`.
  - The phase comes from the skills' activity (`SimSkills.activity`, e.g. `discard:carry:can_0` → carry).
    `SimSkills.activity` is now a property that tells the robot (`RealG2.on_activity`). The twin has no such hook,
    so nothing changes there.
  - One label was fixed. The real run's replayed carry starts with the rehearsed lift (the lift probe is off by
    default), but it was labelled `discard:carry` from its first tick, so the item coming up read as "carry".
    It is now `pick:lift` until the top of the lift (`on_carry("carry")`), as the twin's own merged lift labels it.
    Only the real path replays a carry, so rehearsals and their recorded stages are unchanged.
- **Latched.** After a trip, every later servo tick or gripper command raises the same `ContactTrip` and sends
  nothing. A `finally`, a recovery or the next step of the plan cannot move the arm, and the hand is never opened.
  The latch clears only on the explicit path, checked at the next command:
  1. the vendor's error is cleared (`vendor_safety clear`);
  2. RESET, then START: the gate is open again.
- **Who hears it.**
  - Voice session (`table_live._arm_error`): it says *"I bumped something and stopped."*, the arm goes out of
    service ("it bumped something; a staff member clears it and resets"), `held_for_operator`, and nothing is
    recovered automatically.
  - pick_place: it prints `[real] TRIPPED at <phase>`, the run log has `real.trip`, and the arm holds; `--recover`
    stays the person's choice.
  - `ContactTrip` is in `RealG2.NO_RECOVER`: there is never an automatic way home after a trip.
- **Outside a pick span** nothing changed (a gesture play still watches its own play).

## 2. The payload is the item's estimated weight during the carry

**What the vendor has.**
- `Robot.set_payload` / `get_payload` exist on the GDK. `vendor_assets_thor_1212.md` #7 found them by name on the
  Thor, with payload 0 kg and TCP 0 on both arms (`/data/parameters/system_tool_config.yaml`).
- **Their arguments were never read.** No code or doc in this repo or on this desktop gives the signature: which
  arm, the units, the centre of mass, the struct type. There is no GDK copy here.
- So the GDK call is **not bound**. `pick_guard.gdk_payload_port` returns None with that reason, and the payload half
  stays OFF even when asked for (`ROPLAY_PICK_TRIP=payload` logs why).
- Robot day reads the call: `vendor_safety payload-doc` (read only).

**The sequencing.** It is done and tested against a fake port, ready for the binding:
- **Set** after a confirmed grasp. The close has passed grab's stall checks and the lift (or the lift probe) starts
  (activity `pick:lift:<item>` / `pick:probe:<item>`) with one gripper closed on it. The value is the item's
  estimated mass: the scene's `mass`, the eyes' estimate the squeeze is sized from, without the squeeze's +1 sigma.
  An inflated payload would make the detection less sensitive. With no estimate, nothing is set (said).
- **Back to 0 kg:**
  - on any gripper command that opens: the drop's release, a miss, a put-back;
  - on a trip, before the exception goes up;
  - on an abort: a span ending by an exception (a safety refusal, an error), and any stop RealG2 handles itself
    (console STOP, a lost dead-man, frozen joint readings: `_stopped_by`);
  - at RealG2's start, whatever a previous process left;
  - on RESET (`home.py go`) and on `vendor_safety clear`.
- **A failed set** is logged, and the pick goes on. 0 kg is the more sensitive side.

## The setting (one)

`ROPLAY_PICK_TRIP` is read once per RealG2 and logged:

| value | trip watch | payload |
|---|---|---|
| unset / `on` (default) | ON | OFF |
| `payload` | ON | ON only once the GDK call is bound; until then OFF, with why |
| `off` | OFF | OFF (picks as before 12-13) |

No speed limit, tube, gate rule or other safety check changed.

## Tests (rlwrld-8 desktop, shared with other agents' jobs)

**New: `tests/test_pick_trip.py`, 35 tests (7 marked slow), all pass.**
- **PickGuard alone:**
  - a trip at each phase stops, says where, and stays latched until the explicit clear;
  - payload sequences: lift to drop, a miss, a put-back, aborts by trip / safety refusal / Ctrl-C / error;
  - no estimate, or two hands closed: nothing set; a failing set is logged and never stops the pick;
  - the setting, and the unbound GDK call (not guessed);
  - `payload-doc` reads and never sets.
- **RealG2 on the stubbed GDK:**
  - a trip mid-stream latches the gate and lets go of the arm, then refuses every later servo tick and gripper
    command (nothing is sent), until clear + RESET / START;
  - outside a span, or with `off`, nothing changes;
  - the payload is asked for but unbound;
  - a console STOP resets the payload.
- **The whole real pick path** (`run_pick_place`: SimSkills on RealG2, the twin as the hardware, the live4 can), with
  a vendor that trips mid-phase. For each of reach, grasp, lift, carry, drop and return:
  - `ContactTrip "tripped at <phase>"`;
  - the gate at STOP;
  - **0 arm commands and 0 gripper commands after the trip**;
  - payload 0.

  Without a trip: the watch is read on every tick, every phase streams, the payload is set once to the can's
  estimate at the lift and back to 0 at the release, and the receipt is `ok`.
- **Voice:** "I bumped something and stopped.", out of service, no automatic way home.

**Full suite, before (d3e4735) vs after (88ef198):**

| run | failed | passed | skipped | xfailed | errors |
|---|---|---|---|---|---|
| before | 23 | 2718 | 70 | 2 | 41 |
| after | 22 | 2754 | 70 | 1 | 47 |

- **No test that passed before fails now.** The one before-failure that now passes is charctl_m4's
  idle hand-back, a timing test.
- **The errors are the same three kinds in both runs:**
  - 1 collection error (no `aiohttp` here);
  - 4 setup errors (lerobot21: no ffmpeg writer / pyarrow);
  - the rest is this machine's known GC / switch-interval teardown error (36 before, 42 after). It hits different
    tests each run and comes after the test body has passed. It also shows on d3e4735 itself (checked with
    `git stash`).
- **The 2 → 1 xfailed** is the same single xfail test (the burger box). In the before-run its teardown hit that flake
  too, and pytest counts that as a second xfail.
- **The 22 failures** are all environment ones (lerobot / teleop / factory assets without their packages, render
  guard, models, stance, twin eyes coverage) and were in the before-run too.
- The brief's "5 known failures" are the Mac's; this desktop lacks several optional packages.
- One earlier after-run hung in `test_table_live::test_speech_mid_lift...`: a brain thread blocked inside
  `os.fork()` (`rehearse_par`, fork from a threaded process, under heavy load). It passed in isolation and in the
  clean full re-run. It is unrelated to this change, but the fork-with-threads hang can recur.

**Scorecard.** It can't run as designed here: L1 / L2-capture need `data/robot/capture_1211` and SAM 3, and `agree`
needs the Thor logs, and none of these are on this desktop. Its L2 **grid** (48 twin cases: 24 mat spots × can /
cube, 1 try from the tucked start) was run on both codes, with the same jobs script:
- before: can 8/24, cube 13/24;
- after: can 8/24, cube 13/24;
- **0 flips**, and the same grip and the same failure reason in all 48 cases. These are exactly the Mac's scored
  merged_b580877 grid numbers (can 8/24, cube 13/24).

The twin path has nothing new: `pick_span` and `on_activity` are no-ops without RealG2. The bit-identical rehearsal
tests (`test_rehearsal_speed` golden looks, `test_split_rehearsal`) pass.

## Robot check protocol (tomorrow; user present at the e-stop)

**Pass = 0 false trips in steps 2-3, and the tap in step 4 trips.**

Setup (Thor; as in the runbook):
```bash
cd ~/roplay_git && source ~/app/env.sh ~/app >/dev/null 2>&1; export ROPLAY_DATA=/data/roplay
B=/data/roplay/brain-venv/bin/python
unset ROPLAY_PICK_TRIP          # the default: trip watch ON, payload OFF (the GDK call isn't bound yet)
```
Mac, each fresh look: `$E scripts/eyes_scene.py --grab "<thing>" --push`. It prints the scene path and obj id.

**0. Detection on, and the payload call read (nothing moves).**
```bash
$B -m roplay.runtime.g2.vendor_safety show         # expect "enabled": true, "sensitivity": 2 (bring-up turned it on)
$B -m roplay.runtime.g2.vendor_safety payload-doc  # READ ONLY: set_payload's docstring + get_payload now
```
- If `show` reads OFF: run `$B -m roplay.runtime.g2.vendor_safety on`, then `show` again.
- `payload-doc` prints JSON. Copy it into the robot-day notes: that is what binding the payload needs. Its
  `get_payload` should read 0 kg on both arms.

**1. Push test, nothing streaming (as 12-12 step 2).** This confirms the trip is visible to us.
```bash
$B -m roplay.runtime.g2.vendor_safety watch 60     # push the forearm gently: expect "TRIP (contact)"
$B -m roplay.runtime.g2.vendor_safety show         # note error_code / control_mode / mode
$B -m roplay.runtime.g2.vendor_safety clear        # (only if error_code != 0) then console RESET, START
```

**2. Empty-hand lift: an empty can (about 15 g), the whole pick path.**
- *User*: an empty can on the table, the bin in its spot. *Operator*: a fresh look of "the empty can".
- Rehearse: `$B -m roplay.runtime.g2.pick_place /data/roplay/eyes/<stamp>/scene.yaml obj_N`
- User says go. Console START, dead-man held. Then:
  `$B -u -m roplay.runtime.g2.pick_place /data/roplay/eyes/<stamp>/scene.yaml obj_N --real`
- **Pass:**
  - no `TRIPPED` line;
  - the RESULT is done or a grip miss, never `ContactTrip`;
  - `[safety] ok True`;
  - the log `/data/roplay/a1/<time>_obj_N.json` has `safety.contact_trip` null and `safety.pick_guard.watch` true.
- Repeat 2x.

**3. Full-can lift (0.37 kg, payload still 0 kg).** This is the false-trip test.
- Same as step 2, with a full can. Pass as in step 2. Repeat 3x.
- A trip here (most likely at lift or carry) is the case the payload is for.
  1. Write down the phase and `peak_disturbance_nm` from the log's `safety.contact_trip`.
  2. `clear`, take the can out by hand, then RESET.
  3. Do NOT lower the sensitivity. Report it: binding `set_payload` (from step 0's printout) comes next.

**4. Light tap on the arm mid-carry: it must still trip.**
- Full can again (steps 2-3 commands). While the can is carried to the bin (the console shows `discard:carry`;
  about 1-2 s after the lift), the user taps the forearm lightly once.
- **Pass:**
  - `[real] TRIPPED at carry` (or at lift / drop if the tap landed there);
  - pick_place prints `stopped ... held_for_operator`;
  - the console shows STOPPED, and the arm holds with the can still in the hand: the hand does NOT open;
  - the log's `real.trip.phase` is set, and the receipt `contact_trip.kind` is `"contact"`.
- **Fail:** no trip after a tap the user calls clear. Try once more, a little firmer. Then stop and report.
- **Clear, in order:**
  1. hold the can and take it out by hand;
  2. `$B -m roplay.runtime.g2.vendor_safety show`;
  3. if `error_code` is not 0: `$B -m roplay.runtime.g2.vendor_safety clear`;
  4. console RESET, then START.

**Optional, voice.** Same tap with a talk session, as in runbook step 3:
`$B -m roplay.runtime.g2.talk_table --real --scene <fresh scene> --persona rookie "Put the can in the bin please."`
The robot should say *"I bumped something and stopped."* and refuse further arm tools.

**Undo.** `export ROPLAY_PICK_TRIP=off` brings back picks as before 12-13; it is read at each RealG2. The vendor's
detection itself is `vendor_safety off`.

## Open questions

1. **The payload call's arguments.** Step 0 reads them. Then binding is a few lines in `gdk_payload_port`, and the
   payload is ON only after a full-can lift with it set shows no trip and a tap still trips. Also: does
   `set_payload` take effect at once, for both gravity comp and the collision observer (vendor_assets #3)? Does the
   OmniPicker count as payload?
2. **What our servo stream sees on a trip** has still not been observed: the error code, control_mode 3 → 1, or
   mode → STOP. The watch treats any of them as a trip.
   - If the MC switches control_mode during normal picks (for example at the gripper close), that is a false trip.
     Steps 2-3 show it.
   - If the vendor auto-returns to the previous mode after the checkout window without an error, a trip between two
     servo segments of the same span is still seen (the baseline is the span's start). Between two spans, only the
     error / STOP check at the span's start is left.
3. **Abort with the item in the hand.** The brief says 0 kg on any abort, and that is what it does for STOP,
   refusals, errors and trips, even when the item is still in the hand. This is the more sensitive side, but a held
   full can could then false-trip while it waits.
   A **stop word** ("wait!": the reflex hold) is not treated as an abort. The skills return "stopped" with the item in
   the hand, and the session goes on (a put-back, or the drop), so the payload stays at the item's mass. Should a
   stop word reset it too?
4. **The estimate.** It is the eyes' scene mass, known before the lift. The pick's own weighing (`payload` record,
   after the lift probe) is usually better but comes later. Updating the payload to it mid-hold is not done.
