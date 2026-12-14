# scorecard diff: pickfix2_d6e2c1d -> rspeed_before_a74eb8e
A pickfix2_d6e2c1d: state 86a8047a81cd+520efdb9, commit d6e2c1d; B rspeed_before_a74eb8e: state 6e0c2e3e8ccc+a09cc598, commit a74eb8e
Counts: k/n rate [95 % Wilson]; flips paired by case (won = fail -> pass, lost = pass -> fail); p = exact McNemar on the flips; measurements: median, cases worse/better by more than the tolerance (sign test). Where the runs' case sets differ (quick vs full), both sides count only the shared cases.

## l2: 25 of 32 metric x kind rows unchanged (eyes_to_bin, grid, rehearse, rehearse_s)
| metric | kind | A | B | change | won / lost | p | |
|---|---|---|---|---|---|---|---|
| rehearse_s | coke can | med 11.1 (n 40) | med 15.7 (n 40) | +4.6 |  |  |  |
| rehearse_s | clear bottle | med 8.6 (n 24) | med 11.4 (n 24) | +2.8 |  |  |  |
| rehearse_s | paper cup | med 11.2 (n 32) | med 12.2 (n 32) | +1.0 |  |  |  |
| rehearse_s | flashlight lying | med 1.7 (n 6) | med 2.8 (n 6) | +1.1 |  |  |  |
| rehearse_s | yellow ball | med 10.9 (n 18) | med 12.1 (n 18) | +1.2 |  |  |  |
| rehearse_s | flashlight standing | med 7.0 (n 6) | med 8.7 (n 6) | +1.7 |  |  |  |
| rehearse_s | white ball | med 8.2 (n 6) | med 10.1 (n 6) | +1.9 |  |  |  |

## Flips (cases that changed)

**Worse beyond noise:** none
**Better beyond noise:** none
**Merge rule:** passes (no kind worse beyond noise)
