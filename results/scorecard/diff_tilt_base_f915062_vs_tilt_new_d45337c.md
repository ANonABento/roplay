# scorecard diff: tilt_base_f915062 -> tilt_new_d45337c
A tilt_base_f915062: state 59aed0ba2a7c+9726f87a, commit f915062, quick; B tilt_new_d45337c: state 8691e2b1e402+ed9912e3, commit d45337c, quick
Counts: k/n rate [95 % Wilson]; flips paired by case (won = fail -> pass, lost = pass -> fail); p = exact McNemar on the flips; measurements: median, cases worse/better by more than the tolerance (sign test). Where the runs' case sets differ (quick vs full), both sides count only the shared cases.

## l2: 21 of 32 metric x kind rows unchanged (eyes_to_bin, grid, rehearse, rehearse_s)
| metric | kind | A | B | change | won / lost | p | |
|---|---|---|---|---|---|---|---|
| rehearse | coke can | 8/14 57% [33-79] | 9/14 64% [39-84] | +7 pts | 2 / 1 | 1.0 |  |
| rehearse | rubiks cube | 6/14 43% [21-67] | 7/14 50% [27-73] | +7 pts | 1 / 0 | 1.0 |  |
| rehearse | paper cup | 3/11 27% [10-57] | 0/11 0% [0-26] | -27 pts | 0 / 3 | 0.25 |  |
| eyes_to_bin | coke can | 8/14 57% [33-79] | 9/14 64% [39-84] | +7 pts | 2 / 1 | 1.0 |  |
| eyes_to_bin | rubiks cube | 6/14 43% [21-67] | 7/14 50% [27-73] | +7 pts | 1 / 0 | 1.0 |  |
| eyes_to_bin | paper cup | 3/12 25% [9-53] | 0/12 0% [0-24] | -25 pts | 0 / 3 | 0.25 |  |
| rehearse_s | coke can | med 15.0 (n 14) | med 18.1 (n 14) | +3.1 |  |  |  |
| rehearse_s | rubiks cube | med 4.8 (n 14) | med 7.3 (n 14) | +2.5 |  |  |  |
| rehearse_s | paper cup | med 11.5 (n 11) | med 15.4 (n 11) | +3.9 |  |  |  |
| rehearse_s | black sock | med 13.4 (n 6) | med 5.6 (n 6) | -7.8 |  |  |  |
| rehearse_s | yellow ball | med 13.4 (n 6) | med 11.4 (n 6) | -2.0 |  |  |  |

## agree: 3 of 3 metric x kind rows unchanged (as_run)

## Flips (cases that changed)
- l2 rehearse coke can: lost L06_sweep/look:coke can
- l2 rehearse coke can: won L03_00:coke can, L03_sweep/look:coke can
- l2 rehearse rubiks cube: won L10_00:rubiks cube
- l2 rehearse paper cup: lost L05_00:paper cup, L05_sweep/look:paper cup, L10_sweep/look:paper cup
- l2 eyes_to_bin coke can: lost L06_sweep/look:coke can
- l2 eyes_to_bin coke can: won L03_00:coke can, L03_sweep/look:coke can
- l2 eyes_to_bin rubiks cube: won L10_00:rubiks cube
- l2 eyes_to_bin paper cup: lost L05_00:paper cup, L05_sweep/look:paper cup, L10_sweep/look:paper cup

**Worse beyond noise:** none
**Better beyond noise:** none
**Merge rule:** passes (no kind worse beyond noise)
