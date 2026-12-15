# scorecard diff: tilt_base_f915062_l1 -> itempose_e847b07
A tilt_base_f915062_l1: state 59aed0ba2a7c+ed9912e3, commit f915062, quick; B itempose_e847b07: state 060e9f689695+ed9912e3, commit e847b07, quick
Counts: k/n rate [95 % Wilson]; flips paired by case (won = fail -> pass, lost = pass -> fail); p = exact McNemar on the flips; measurements: median, cases worse/better by more than the tolerance (sign test). Where the runs' case sets differ (quick vs full), both sides count only the shared cases.

## l1: 44 of 68 metric x kind rows unchanged (bin_1205, bin_seen, centre_mm, centre_mm_1205, cube_size_mm_1205, fit, found_1205, loaded, look_s, named, offered, shape, size_mm, table, target_1205)
| metric | kind | A | B | change | won / lost | p | |
|---|---|---|---|---|---|---|---|
| look_s | (look) | med 13.4 (n 20) | med 14.6 (n 20) | +1.2 |  |  |  |
| fit | coke can | 9/14 64% [39-84] | 10/14 71% [45-88] | +7 pts | 1 / 0 | 1.0 |  |
| fit | paper cup | 8/11 73% [43-90] | 6/11 55% [28-79] | -18 pts | 0 / 2 | 0.5 |  |
| fit | black sock | 2/6 33% [10-70] | 1/6 17% [3-56] | -17 pts | 0 / 1 | 1.0 |  |
| fit | yellow ball | 5/6 83% [44-97] | 6/6 100% [61-100] | +17 pts | 1 / 0 | 1.0 |  |
| fit | flashlight standing | 1/2 50% [10-90] | 0/2 0% [0-66] | -50 pts | 0 / 1 | 1.0 |  |
| shape | paper cup | 11/11 100% [74-100] | 9/11 82% [52-95] | -18 pts | 0 / 2 | 0.5 |  |
| size_mm | coke can | med 4.2 (n 14) | med 3.6 (n 14) | -0.6 | 0 / 0 | 1.0 |  |
| size_mm | paper cup | med 4.0 (n 11) | med 4.5 (n 11) | +0.5 | 0 / 2 | 0.5 |  |
| size_mm | clear bottle | med 3.3 (n 8) | med 2.7 (n 8) | -0.6 | 0 / 0 | 1.0 |  |
| size_mm | flashlight lying | med 9.5 (n 2) | med 10.1 (n 2) | +0.6 | 0 / 0 | 1.0 |  |
| size_mm | black sock | med 6.7 (n 6) | med 7.2 (n 6) | +0.5 | 0 / 1 | 1.0 |  |
| size_mm | yellow ball | med 3.9 (n 6) | med 3.4 (n 6) | -0.5 | 0 / 0 | 1.0 |  |
| size_mm | flashlight standing | med 5.2 (n 2) | med 6.5 (n 2) | +1.3 | 0 / 1 | 1.0 |  |
| size_mm | white ball | med 2.4 (n 2) | med 2.1 (n 2) | -0.3 | 0 / 0 | 1.0 |  |
| centre_mm | coke can | med 7.3 (n 14) | med 7.2 (n 14) | -0.1 | 0 / 0 | 1.0 |  |
| centre_mm | rubiks cube | med 7.7 (n 14) | med 7.9 (n 14) | +0.2 | 0 / 0 | 1.0 |  |
| centre_mm | paper cup | med 5.9 (n 11) | med 5.8 (n 11) | -0.1 | 0 / 1 | 1.0 |  |
| centre_mm | clear bottle | med 4.2 (n 8) | med 4.0 (n 8) | -0.2 | 0 / 0 | 1.0 |  |
| centre_mm | flashlight lying | med 8.5 (n 2) | med 8.3 (n 2) | -0.2 | 0 / 0 | 1.0 |  |
| centre_mm | black sock | med 6.9 (n 6) | med 7.2 (n 6) | +0.3 | 0 / 0 | 1.0 |  |
| centre_mm | yellow ball | med 5.5 (n 6) | med 4.7 (n 6) | -0.8 | 0 / 0 | 1.0 |  |
| centre_mm | flashlight standing | med 9.7 (n 2) | med 9.8 (n 2) | +0.1 | 0 / 0 | 1.0 |  |
| centre_mm | white ball | med 3.7 (n 2) | med 3.5 (n 2) | -0.2 | 0 / 0 | 1.0 |  |

## Flips (cases that changed)
- l1 fit coke can: won L05_sweep/look:coke can
- l1 fit paper cup: lost L06_sweep/look:paper cup, L08_00:paper cup
- l1 fit black sock: lost L04_00:black sock
- l1 fit yellow ball: won L08_00:yellow ball
- l1 fit flashlight standing: lost L07_00:flashlight standing
- l1 shape paper cup: lost L06_sweep/look:paper cup, L08_00:paper cup

**Worse beyond noise:** none
**Better beyond noise:** none
**Merge rule:** passes (no kind worse beyond noise)
