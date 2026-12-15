# scorecard diff: tilt_new_d45337c -> itempose_e847b07
A tilt_new_d45337c: state 8691e2b1e402+ed9912e3, commit d45337c, quick; B itempose_e847b07: state 060e9f689695+ed9912e3, commit e847b07, quick
Counts: k/n rate [95 % Wilson]; flips paired by case (won = fail -> pass, lost = pass -> fail); p = exact McNemar on the flips; measurements: median, cases worse/better by more than the tolerance (sign test). Where the runs' case sets differ (quick vs full), both sides count only the shared cases.

## l2: 17 of 32 metric x kind rows unchanged (eyes_to_bin, grid, rehearse, rehearse_s)
| metric | kind | A | B | change | won / lost | p | |
|---|---|---|---|---|---|---|---|
| rehearse | coke can | 9/14 64% [39-84] | 8/14 57% [33-79] | -7 pts | 1 / 2 | 1.0 |  |
| rehearse | rubiks cube | 7/14 50% [27-73] | 6/14 43% [21-67] | -7 pts | 0 / 1 | 1.0 |  |
| rehearse | paper cup | 0/11 0% [0-26] | 1/11 9% [2-38] | +9 pts | 1 / 0 | 1.0 |  |
| rehearse | black sock | 2/6 33% [10-70] | 1/6 17% [3-56] | -17 pts | 0 / 1 | 1.0 |  |
| eyes_to_bin | coke can | 9/14 64% [39-84] | 8/14 57% [33-79] | -7 pts | 1 / 2 | 1.0 |  |
| eyes_to_bin | rubiks cube | 7/14 50% [27-73] | 6/14 43% [21-67] | -7 pts | 0 / 1 | 1.0 |  |
| eyes_to_bin | paper cup | 0/12 0% [0-24] | 1/12 8% [2-35] | +8 pts | 1 / 0 | 1.0 |  |
| eyes_to_bin | black sock | 2/6 33% [10-70] | 1/6 17% [3-56] | -17 pts | 0 / 1 | 1.0 |  |
| rehearse_s | coke can | med 18.1 (n 14) | med 15.7 (n 14) | -2.4 |  |  |  |
| rehearse_s | rubiks cube | med 7.3 (n 14) | med 5.6 (n 14) | -1.7 |  |  |  |
| rehearse_s | clear bottle | med 10.3 (n 8) | med 12.6 (n 8) | +2.3 |  |  |  |
| rehearse_s | paper cup | med 15.4 (n 11) | med 10.9 (n 11) | -4.5 |  |  |  |
| rehearse_s | yellow ball | med 11.4 (n 6) | med 13.1 (n 6) | +1.7 |  |  |  |
| rehearse_s | flashlight standing | med 9.1 (n 2) | med 10.7 (n 2) | +1.6 |  |  |  |
| rehearse_s | white ball | med 10.7 (n 2) | med 13.1 (n 2) | +2.4 |  |  |  |

## agree: 3 of 3 metric x kind rows unchanged (as_run)

## Flips (cases that changed)
- l2 rehearse coke can: lost L03_sweep/look:coke can, L09b_sweep/look:coke can
- l2 rehearse coke can: won L06_sweep/look:coke can
- l2 rehearse rubiks cube: lost L10_00:rubiks cube
- l2 rehearse paper cup: won L10_sweep/look:paper cup
- l2 rehearse black sock: lost L04_00:black sock
- l2 eyes_to_bin coke can: lost L03_sweep/look:coke can, L09b_sweep/look:coke can
- l2 eyes_to_bin coke can: won L06_sweep/look:coke can
- l2 eyes_to_bin rubiks cube: lost L10_00:rubiks cube
- l2 eyes_to_bin paper cup: won L10_sweep/look:paper cup
- l2 eyes_to_bin black sock: lost L04_00:black sock

**Worse beyond noise:** none
**Better beyond noise:** none
**Merge rule:** passes (no kind worse beyond noise)
