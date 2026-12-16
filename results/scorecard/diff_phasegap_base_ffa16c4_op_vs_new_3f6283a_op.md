# scorecard diff: phasegap_base_ffa16c4_op -> phasegap_new_3f6283a_op
A phasegap_base_ffa16c4_op: state 59aed0ba2a7c+95bcdfc2, commit ffa16c4, quick; B phasegap_new_3f6283a_op: state d119f40d6e6b+ca8d1427, commit 3f6283a, quick
Counts: k/n rate [95 % Wilson]; flips paired by case (won = fail -> pass, lost = pass -> fail); p = exact McNemar on the flips; measurements: median, cases worse/better by more than the tolerance (sign test). Where the runs' case sets differ (quick vs full), both sides count only the shared cases.

## l2: 15 of 32 metric x kind rows unchanged (eyes_to_bin, grid, rehearse, rehearse_s)
| metric | kind | A | B | change | won / lost | p | |
|---|---|---|---|---|---|---|---|
| rehearse | rubiks cube | 5/14 36% [16-61] | 6/14 43% [21-67] | +7 pts | 1 / 0 | 1.0 |  |
| rehearse | black sock | 0/6 0% [0-39] | 2/6 33% [10-70] | +33 pts | 2 / 0 | 0.5 |  |
| rehearse | yellow ball | 0/6 0% [0-39] | 6/6 100% [61-100] | +100 pts | 6 / 0 | 0.0312 | BETTER |
| rehearse | white ball | 0/2 0% [0-66] | 2/2 100% [34-100] | +100 pts | 2 / 0 | 0.5 |  |
| eyes_to_bin | rubiks cube | 5/14 36% [16-61] | 6/14 43% [21-67] | +7 pts | 1 / 0 | 1.0 |  |
| eyes_to_bin | black sock | 0/6 0% [0-39] | 2/6 33% [10-70] | +33 pts | 2 / 0 | 0.5 |  |
| eyes_to_bin | yellow ball | 0/6 0% [0-39] | 6/6 100% [61-100] | +100 pts | 6 / 0 | 0.0312 | BETTER |
| eyes_to_bin | white ball | 0/2 0% [0-66] | 2/2 100% [34-100] | +100 pts | 2 / 0 | 0.5 |  |
| rehearse_s | coke can | med 22.2 (n 14) | med 12.1 (n 14) | -10.1 |  |  |  |
| rehearse_s | rubiks cube | med 5.5 (n 14) | med 3.5 (n 14) | -2.0 |  |  |  |
| rehearse_s | clear bottle | med 16.8 (n 8) | med 6.3 (n 8) | -10.5 |  |  |  |
| rehearse_s | paper cup | med 15.0 (n 11) | med 6.5 (n 11) | -8.5 |  |  |  |
| rehearse_s | flashlight lying | med 3.2 (n 2) | med 1.6 (n 2) | -1.6 |  |  |  |
| rehearse_s | long screw | med 3.7 (n 4) | med 1.9 (n 4) | -1.8 |  |  |  |
| rehearse_s | yellow ball | med 25.4 (n 6) | med 7.9 (n 6) | -17.5 |  |  |  |
| rehearse_s | flashlight standing | med 11.4 (n 2) | med 5.7 (n 2) | -5.7 |  |  |  |
| rehearse_s | white ball | med 24.0 (n 2) | med 6.4 (n 2) | -17.6 |  |  |  |

## agree: 3 of 3 metric x kind rows unchanged (as_run)

## Flips (cases that changed)
- l2 rehearse rubiks cube: won L03_00:rubiks cube
- l2 rehearse black sock: won L04_00:black sock, L04_sweep/look:black sock
- l2 rehearse yellow ball: won L04_00:yellow ball, L04_sweep/look:yellow ball, L05_00:yellow ball, L05_sweep/look:yellow ball, L08_00:yellow ball, L08_sweep/look:yellow ball
- l2 rehearse white ball: won L07_00:white ball, L07_sweep/look:white ball
- l2 eyes_to_bin rubiks cube: won L03_00:rubiks cube
- l2 eyes_to_bin black sock: won L04_00:black sock, L04_sweep/look:black sock
- l2 eyes_to_bin yellow ball: won L04_00:yellow ball, L04_sweep/look:yellow ball, L05_00:yellow ball, L05_sweep/look:yellow ball, L08_00:yellow ball, L08_sweep/look:yellow ball
- l2 eyes_to_bin white ball: won L07_00:white ball, L07_sweep/look:white ball

**Worse beyond noise:** none
**Better beyond noise:** l2 rehearse yellow ball, l2 eyes_to_bin yellow ball
**Merge rule:** passes (no kind worse beyond noise)
