# scorecard diff: tilt_base_f915062 -> itemframe_bdd9f5e
A tilt_base_f915062: state 59aed0ba2a7c+9726f87a, commit f915062, quick; B itemframe_bdd9f5e: state a5bacc77a10a+9726f87a, commit bdd9f5e, quick
Counts: k/n rate [95 % Wilson]; flips paired by case (won = fail -> pass, lost = pass -> fail); p = exact McNemar on the flips; measurements: median, cases worse/better by more than the tolerance (sign test). Where the runs' case sets differ (quick vs full), both sides count only the shared cases.

## l2: 19 of 32 metric x kind rows unchanged (eyes_to_bin, grid, rehearse, rehearse_s)
| metric | kind | A | B | change | won / lost | p | |
|---|---|---|---|---|---|---|---|
| rehearse | coke can | 8/14 57% [33-79] | 8/14 57% [33-79] | +0 pts | 3 / 3 | 1.0 |  |
| rehearse | rubiks cube | 6/14 43% [21-67] | 4/14 29% [12-55] | -14 pts | 0 / 2 | 0.5 |  |
| rehearse | paper cup | 3/11 27% [10-57] | 1/11 9% [2-38] | -18 pts | 0 / 2 | 0.5 |  |
| rehearse | black sock | 2/6 33% [10-70] | 1/6 17% [3-56] | -17 pts | 0 / 1 | 1.0 |  |
| eyes_to_bin | coke can | 8/14 57% [33-79] | 8/14 57% [33-79] | +0 pts | 3 / 3 | 1.0 |  |
| eyes_to_bin | rubiks cube | 6/14 43% [21-67] | 4/14 29% [12-55] | -14 pts | 0 / 2 | 0.5 |  |
| eyes_to_bin | paper cup | 3/12 25% [9-53] | 1/12 8% [2-35] | -17 pts | 0 / 2 | 0.5 |  |
| eyes_to_bin | black sock | 2/6 33% [10-70] | 1/6 17% [3-56] | -17 pts | 0 / 1 | 1.0 |  |
| rehearse_s | coke can | med 15.0 (n 14) | med 16.0 (n 14) | +1.0 |  |  |  |
| rehearse_s | rubiks cube | med 4.8 (n 14) | med 3.8 (n 14) | -1.0 |  |  |  |
| rehearse_s | paper cup | med 11.5 (n 11) | med 7.8 (n 11) | -3.7 |  |  |  |
| rehearse_s | black sock | med 13.4 (n 6) | med 6.2 (n 6) | -7.2 |  |  |  |
| rehearse_s | yellow ball | med 13.4 (n 6) | med 10.7 (n 6) | -2.7 |  |  |  |

## agree: 3 of 3 metric x kind rows unchanged (as_run)

## Flips (cases that changed)
- l2 rehearse coke can: lost L05_00:coke can, L05_sweep/look:coke can, L09b_sweep/look:coke can
- l2 rehearse coke can: won L03_00:coke can, L10_00:coke can, L10_sweep/look:coke can
- l2 rehearse rubiks cube: lost L03_00:rubiks cube, L03_sweep/look:rubiks cube
- l2 rehearse paper cup: lost L05_00:paper cup, L05_sweep/look:paper cup
- l2 rehearse black sock: lost L04_00:black sock
- l2 eyes_to_bin coke can: lost L05_00:coke can, L05_sweep/look:coke can, L09b_sweep/look:coke can
- l2 eyes_to_bin coke can: won L03_00:coke can, L10_00:coke can, L10_sweep/look:coke can
- l2 eyes_to_bin rubiks cube: lost L03_00:rubiks cube, L03_sweep/look:rubiks cube
- l2 eyes_to_bin paper cup: lost L05_00:paper cup, L05_sweep/look:paper cup
- l2 eyes_to_bin black sock: lost L04_00:black sock

**Worse beyond noise:** none
**Better beyond noise:** none
**Merge rule:** passes (no kind worse beyond noise)
