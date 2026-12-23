# scorecard diff: rspeed_before_a74eb8e -> rspeed_after
A rspeed_before_a74eb8e: state 6e0c2e3e8ccc+a09cc598, commit a74eb8e; B rspeed_after: state 51d0519f198b+972161d4, commit 1369196
Counts: k/n rate [95 % Wilson]; flips paired by case (won = fail -> pass, lost = pass -> fail); p = exact McNemar on the flips; measurements: median, cases worse/better by more than the tolerance (sign test). Where the runs' case sets differ (quick vs full), both sides count only the shared cases.

## l2: 23 of 32 metric x kind rows unchanged (eyes_to_bin, grid, rehearse, rehearse_s)
| metric | kind | A | B | change | won / lost | p | |
|---|---|---|---|---|---|---|---|
| rehearse_s | coke can | med 15.7 (n 40) | med 10.1 (n 40) | -5.6 |  |  |  |
| rehearse_s | clear bottle | med 11.4 (n 24) | med 8.1 (n 24) | -3.3 |  |  |  |
| rehearse_s | paper cup | med 12.2 (n 32) | med 10.1 (n 32) | -2.1 |  |  |  |
| rehearse_s | black sock | med 8.6 (n 18) | med 5.7 (n 18) | -2.9 |  |  |  |
| rehearse_s | flashlight lying | med 2.8 (n 6) | med 1.6 (n 6) | -1.2 |  |  |  |
| rehearse_s | long screw | med 3.2 (n 10) | med 1.8 (n 10) | -1.4 |  |  |  |
| rehearse_s | yellow ball | med 12.1 (n 18) | med 9.6 (n 18) | -2.5 |  |  |  |
| rehearse_s | flashlight standing | med 8.7 (n 6) | med 6.4 (n 6) | -2.3 |  |  |  |
| rehearse_s | white ball | med 10.1 (n 6) | med 7.6 (n 6) | -2.5 |  |  |  |

## Flips (cases that changed)

**Worse beyond noise:** none
**Better beyond noise:** none
**Merge rule:** passes (no kind worse beyond noise)
