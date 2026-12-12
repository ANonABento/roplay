# Overnight 12-12 → 12-13: scored merges and the morning robot plan

Every change below was judged by `scripts/scorecard.py` (see docs/benchmark_plan.md, docs/research/scorecard_1212.md).
New baseline: **merged_b580877** (`results/scorecard/merged_b580877.json`, diff vs base_43becaa in
`results/scorecard/diff_base_43becaa_vs_merged_b580877.md`). Nothing is worse beyond noise; nothing was deployed to the Thor.

## Merged into g2-runtime

| merge | what | scorecard |
|---|---|---|
| 1e70de4 | the scorecard itself | baseline base_43becaa |
| 3478207 | pick fixes: hold line keeps floor-bound grips (ranked lower), a gate stop in the drop lets the next grip try, low drop in the bin, miss check, squeeze by item; grip-force sketch behind `ROPLAY_GRIP_FORCE` (off) | yellow ball 11→15, others within noise (docs/research/pick_fixes_1212.md s8-9) |
| a452008 | eyes fit: trim bias given back, open-top height from the rim, colour-mask width without the extra pixel, a mask over the top is no width, one mask over two things split | docs/research/eyes_fit_1212.md |
| b580877 | rehearsal speed: early exits, batched IK restarts, vectorised finger sections; 0 flips | Mac -9 % (paired), Thor estimate ~3 s of 33 s (docs/research/rehearse_speed_1212.md) |

## Base_43becaa → merged_b580877 (key rows)

| kind | L1 fit | L2 rehearse | median rehearse s |
|---|---|---|---|
| coke can | 22→28/40 | 19→22/40 | |
| rubiks cube | 34→36/38 | 18→18/38 | 5.4→3.4 |
| clear bottle | 10→21/24 (better) | 22→24/24 | 9.6→7.3 |
| paper cup | 12→20/32 (better) | 4→7/32 | 18.4→13.6 |
| yellow ball | 4→14/18 (better) | 11→18/18 (better) | |

- Grid: can 10→8, cube 11→13; both within noise and the hold line's known cost.
- Named cube: 76→84/84.
- Twin-vs-robot agreement is unchanged at 4/14 (twin says "held" on every real try).

## Not merged (needs the robot or the user)

- **Twin hold** (`worktree-agent-ace1de23db6290590`, docs/research/twin_hold_1212.md):
  - The close stops at the stall, the lift check is in place, and the real can mass is used. Agreement went 4→5/14 on the robot's own close.
  - With pessimistic draws, the vendor-range set reaches 7/14 on the robot's close with no false refusals. On the rehearsal close it is 5/14, and it refuses the 12-04 cube and both 12-05 top grips: the twin stops 2.5 mm inside, while the robot met cubes 11.6-15 mm deep.
  - Blocked on the gripper's force law.
- **Table gap 12 mm** (`worktree-agent-a93b938d6fc5ba133`): recommend don't ship.

## Morning robot plan (needs the user's go; the robot was with the social session)

0. Pre-checks: console log, gate, processes, `who`, other sessions.
   - AgiBot collision detection is now ON (medium, global; social session, user OK'd 12-12 ~18:35). The payload is 0 kg, so a held full can may false-trip it.
   - Our TripWatch latches STOP only in gesture plays, not picks. Ask the user before the first pick. Payload set/reset and a trip watch in picks are safety changes and need a go.
1. Deploy b580877 to the Thor (push + pull; restart the warm eyes worker).
2. Read-only GDK check for a per-grasp force argument:
   `python3 -c "import agibot_gdk as g; print([n for n in dir(g.Robot) if 'effector' in n.lower() or 'force' in n.lower()]); help(g.Robot.move_end_effector_joint)"`
3. Gripper force law, one check (not per item): close on a gauge at a few depths and hold 3 s; read the gauge vs the effort reading. Force-set → twin uses the vendor range (drop the stall-stop close). Lag-set → the range needs the real N per mm.
4. L3 protocol baseline (docs/benchmark_plan.md): demo items + 2-3 others × 4 spots × 2 tries. Log held/dropped at **every** lift, since the 14 labels are the twin's bottleneck.
5. Demo 1 by voice: 3 different items in a row into the bin.
