# Demo 1, morning of 12-15: runbook

Goal: demo 1 = 3 different items in a row, by voice, into the bin, done properly and fast.

## What changed overnight (12-14 night)

- **The squeeze is a target for the gripper's effort reading, not a depth** (`ROPLAY_GRIP_EFFORT`, on by default; 69d5be5).
  - The vendor teleop showed the full can, pickleball, bottle and cube all hold at the drive's hardest squeeze. That means closing fully, at an effort of about 22.
  - The target comes from the item's weight band and rigidity. A heavy or rigid item closes fully, as the teleop trigger did. A light one closes in steps until the settled effort reads its target.
  - Off switch: `ROPLAY_GRIP_EFFORT=0`, which goes back to the 5.6 mm depth squeeze.
- **Every pick logs gripper effort:**
  - the effort at each squeeze step (`grasp_steps.efforts`);
  - the reading and effort at the top of the lift (`hold_reading`).
- **The miss check on the real robot compares the stall with the item's own measured width, less 10 mm for pad squash** (61992c2).
  - The old rule let go of grips the cameras confirmed, such as the red can, 3 of 3.
  - Whether the item is in the hand is now decided at the top of the lift. A full close on nothing reads 0.0 mm (teleop data), so it can't pass as a hold.
- **The 41 teleop episodes are now 31 labelled attempts plus a LeRobot dataset.** See `docs/research/teleop_vendor_1214.md`.
- **Scorecard:** see the bottom of this file.

## Steps (robot 1)

**1. Power on, then turn collision detection on.** It is OFF after every boot.
```
ssh -i ~/.ssh/id_ed25519_personal agi@10.42.1.101
cd ~/roplay_git && git pull --ff-only && source ~/app/env.sh ~/app
/data/roplay/brain-venv/bin/python -m roplay.runtime.g2.vendor_safety on
```
Read it back. It should say `enabled true`, sensitivity 2, mode 1.

**2. The person presses START in the console**, which arms the dead-man.

**3. Grip trials with the new squeeze**, about 25 min.
- Use put-back mode with the real checks, and payload binding on.
- Put 4 items in the front half of the mat: full can, cube, pickleball, bottle.
```
ROPLAY_DATA=/data/roplay /data/roplay/brain-venv/bin/python scripts/grip_trials.py \
  --phrases "the red cola can,the rubik cube,the yellow ball,the plastic bottle" \
  --per-item 3 --n 12 --payload --checks-on
```
- Watch the `hold_reading` effort and whether each item stays in the air. The report:
  `scripts/grip_trials_report.py`.
- Pass bar: the full can held at least 2 of 3. The others held as before, or better.
- Watch for a carry trip with the full can now actually lifted. Payload binding should cover it.

**4. Pick the demo items** (user decision): 3 of the 4 that held best.

**5. Demo 1 by voice:** 3 items in a row into the bin.
- Payload binding is now the **default** (47ca363, user 12-14). `ROPLAY_PICK_TRIP=watch` turns it off.
- **Before the demo: the tap test.** While the full can is mid-carry, tap the arm. Contact detection must still trip.

## Open, not for this morning

- **The half-empty can:**
  - It crushes at full squeeze and slipped at effort 5–10 in teleop.
  - Its weight band's heavy end asks for a full squeeze, because the eyes can't tell full from half-empty.
  - Next ideas:
    - weigh it on the lift, then re-squeeze;
    - the user's top-down idea: press it down onto the table while closing.
- **The tap test for payload binding** (tap the item mid-carry; it must still trip) is still not done.
- **Calibration:** the table reads as tilted 2° and the floor as −58 mm.

## Scorecard (12-14 night, quick, L2 plan + twin and agreement)

- **Compared:** 4f253e1 (the merged state before today's grip work) with 40b00cd (all of tonight's changes). The diff is in
  `results/scorecard/diff_grip1214_base_4f253e1_vs_head_61992c2.md`.
- **Merge rule: passes.** No case flipped either way, and agreement is unchanged.
- **Watch: rehearsal wall time** went up by a median of 1.3–2.5 s on 6 kinds; it fell 1.8 s on the paper cup.
  - Part of that is CPU contention: tests were running on the Mac during the HEAD run.
  - The effort squeeze can also add settles: up to 3 extra steps on light items, and 1 on a full close, as before.
  - **On the robot:** check the grasp's duration in the receipts this morning. Speed above all.
