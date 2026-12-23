# Grip trials on the robot (12-14 afternoon, robot 1)

**Short version.** We built a self-resetting real-robot loop: look, pick, lift, hold, set it back where it was, then
a check. Running it showed three kinds of trouble. Each is a finding about the real gripper.

1. **Our own checks were dropping good grips.** The real pads squash about 10 mm, so every hold reads 5–29 mm
   narrower than the finger model. The miss check (stall narrower than expected → let go) and the hold check (reading
   at the close command → "empty", let go) both fired on items that were held. Both now run log-only in the trials:
   `ROPLAY_STALL_MISS=log` and `ROPLAY_HOLD_CHECK=log`. The default rules are still on in normal picks and need
   refitting from these labels before demo 1.
2. **The full can (0.37 kg) is never lifted: 0 holds, whatever the grip.**
   - Tilted side grips (20–30°) high on the can: the can tips out. The head camera at the top of the lift shows it
     lying on the table.
   - A shallow side grip (10°): the fingers slide up the can, the reading creeps 72 → 57 mm during the 1 s hold, and
     the can stays standing on the table (depth column check + photo).
   - A top grip: slides off the same way.
   - Light items hold: the cube 6/6 eyes-checked, the half-empty blue can, the ball in runs 1–3.

   So it's the load, not the angle. Most likely too little squeeze force (we never set it; see below), possibly with
   strategy too: grip high, not deep in the hand.
3. **Collision-detection false trips with a full can at 0 kg payload**, as predicted. Payload binding
   (`ROPLAY_PICK_TRIP=payload`, user OK 12-14) stopped them during carries. Trips that remain:
   - the hand coming down onto a can that was never lifted (a real contact: correct);
   - the empty hand rising off a can top (after release).

   After a trip the vendor stays in STOP while it still reads force. Getting out once took detection off for about
   40 s (user OK, both times), then recover, then detection back on.

## The loop (scripts/grip_trials.py, report: scripts/grip_trials_report.py)

**Per try:**
- a fresh eyes look;
- `pick_place --real` with:
  - `ROPLAY_PICK_THEN=put_back` (`rehearse.pick_then`): the pick's own lift, a 1 s hold, then `place(…, "table")`
    pinned to `picked_from`, rehearsed and replayed;
  - `ROPLAY_STALL_MISS=log` and `ROPLAY_HOLD_CHECK=log`;
  - optionally `--payload` and `--side-tilt-max`.

**Labels** (finger readings can't label a hold: a gripper closed on air at its command reads as steady and firm):
- **In the air:** at the top of the lift, `RealG2.snap_head_color` saves the head colour + depth + joints.
  `roplay.perception.left_behind` then counts, afterwards and in its own process, the points still standing in the
  column over the item's spot. On a real look: standing items 248–611 points, an empty spot 19, threshold 40. A clear
  plastic bottle reads 22 standing (depth doesn't see it), so this label isn't valid for transparent items.
- **After:** the next look of the same item (3 tries in a row per item) finds it back within 5 cm of where it was
  picked.
- **Held = gone from its spot in the air AND back on it afterwards.** The user pointed out that "back" alone can't
  tell a hold from a grip that never lifted the item.

**Self-recovery** (anything else stops the loop):
- A tube-only stop with the hand empty: the rehearsed `--recover`.
- A contact trip after the release, with the hand empty and the vendor already out of STOP: our gate reset +
  `--recover` (the user's standing OK, 12-14).
- A clean stop between tries: `touch $ROPLAY_DATA/grip_trials/STOP`.

## Other fixes found by the loop (merged, tested, deployed)

- **The real run refused the ball's rehearsed grip 3 times in a row** ("grip … isn't available"). Cause: the
  grasp search re-solved the rehearsed grip's IK from the parked arm (one start) and landed another elbow 22 mm from
  something. Fix: `RehearsedGrip` now carries the rehearsed arm shape (`seed`). Reproduced and fixed on the Mac;
  413 tests pass.
- **Tube stops after a real slip.** The empty hand's way home wasn't the rehearsed path: the twin held the item, the
  robot didn't. That's when the loop's recover runs.
- **A place's ghost-gripper sweep counted the held item as an obstacle** (13–16 mm over its own spot): `plan_with(held=…)`,
  places only.

## The gripper's force (open)

- Our command is position + speed only (`move_end_effector_joint`). The GDK has no per-grasp gripper force:
  `force_position_control` is arm force control.
- The vendor HAL config (`~/app/conf/hal/uniform_right_config.yaml`) has `default_force: false`,
  `default_force_data: [0.5]`, with 30 N full scale (`ending_range.yaml`). What force the gripper closes with
  when that's false is unknown: about 15 N, or whatever the CAN frame's force byte defaults to.
- The user OK'd changing the vendor config (12-14).

## Next (robot day 12-15)

1. **Teleop one full-can pick.** If a person can lift it with this gripper, the force is enough and the strategy is
   wrong (grip lower, near the centre of mass, deep in the hand, slower lift). If not, it's force or friction.
2. **The force setting:** `default_force: true` with 0.8–1.0, a HAL restart, then the full can again, eyes-checked.
   Squashing the half-empty can is the cost to watch.
3. **Refit the miss and hold rules from these labels**, then turn them back on: the stall offsets of verified holds
   are −0.2 to −23 mm.
4. **Twin hold:** the twin says "held" on every full-can grip the robot dropped. These are the labels it needs
   (`docs/research/twin_hold_1212.md`).
5. **Calibration:** every look warns "table reads 2° tilted, floor −58 mm". The put-back heights and the "set it down"
   moment depend on it (P4 head calibration refit).
6. **Ball and bottle:** often out of reach (y = 0.32, x = 0.89). Put them in the front half next time.

Data: `/data/roplay/grip_trials/2026121414*`, `…15*` (trials.jsonl + verify records), `snaps/` (top-of-lift head
colour + depth), pick logs `/data/roplay/a1/20261214_14*–15*`.
