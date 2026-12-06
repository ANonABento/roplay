# Stage 5: R2 "block the drive" at 0.3 rad/s -- re-run, one change tried, no gain (2026-12-05 overnight)

Twin only, the robot's own profile (0.3 rad/s, no override), published contact, 3 seeds x 30 points,
`scripts/rally_eval.py --mode block` (`out/ping_pong/block5/`).

| run | returned | per seed | topspin drives | fast drives | faults | paddle peak |
|---|---|---|---|---|---|---|
| attack, as is (re-run 12-05) | **66 / 90 = 73%** | 67 / 73 / 80% | 45 / 52 = 87% | **18 / 32 = 56%** | 0 | 0.41 m/s |
| DeepMind hits aimed at the zone, as is | **57 / 90 = 63%** | 53 / 57 / 80% | dm_top 48 / 70 = 69% | -- | 0 | 0.37 m/s |
| attack, set faces ranked with fast balls held + 16 faces re-scored | 66 / 90 = 73% (identical) | | | 18 / 32 | 0 | |
| DeepMind, same change | 57 / 90 = 63% (identical) | | | | 0 | |

The 12-04 numbers reproduce (73% / 62%; fast drives 59% then, 56% now: one ball). G1 (>= 60% of 30 balls
aimed at a called zone, 0 faults) is met in the twin on both shot sets, without margin on the DeepMind set
(seed 2: 53%).

**Tried:** the set face is ranked first by an upper bound that lets *every* ball have the push, but the
profile's fast-ball rule (> 6.5 m/s) holds fast drives still; ranking with those balls held, and
re-scoring 16 instead of 8 reachable faces. **No effect**: the same set faces win every zone (the final
choice already scores the held fast balls correctly). Reverted (no dead options left).

**Where the misses are** (attack, 24 non-returns by the twin's ground truth): the game's own receipts say
69 returned / 18 "return_out" / 3 robot missed, so 3 balls the robot scored as returned were not by the
twin's truth (headline uses the truth, 66). The 18 return_out touched the paddle and went "net or wide"
(9 fast drives held still, 4 topspin held, 3 pushed, 2 gentle fallbacks). None long. So the lever
for fast drives is the **held face** (and contact point) against fast topspin -- a question of the rubber's
grip and restitution at 7-9 m/s, which is exactly the robot-day rubber measurement (stage R1 kit). Tuning
it on the published Sony rubber tonight would fit the twin, not our paddle.

Next (not done): after R1 measures our rubber, re-choose the per-zone set with the measured BallParams;
consider a separate "fast-drive face" per zone when the person is asked for fast drives only.
