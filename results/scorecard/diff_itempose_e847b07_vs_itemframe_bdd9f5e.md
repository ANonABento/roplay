# scorecard diff: itempose_e847b07 -> itemframe_bdd9f5e
A itempose_e847b07: state 060e9f689695+ed9912e3, commit e847b07, quick; B itemframe_bdd9f5e: state a5bacc77a10a+9726f87a, commit bdd9f5e, quick
Counts: k/n rate [95 % Wilson]; flips paired by case (won = fail -> pass, lost = pass -> fail); p = exact McNemar on the flips; measurements: median, cases worse/better by more than the tolerance (sign test). Where the runs' case sets differ (quick vs full), both sides count only the shared cases.

## l1: 67 of 68 metric x kind rows unchanged (bin_1205, bin_seen, centre_mm, centre_mm_1205, cube_size_mm_1205, fit, found_1205, loaded, look_s, named, offered, shape, size_mm, table, target_1205)
| metric | kind | A | B | change | won / lost | p | |
|---|---|---|---|---|---|---|---|
| look_s | (look) | med 14.6 (n 20) | med 13.0 (n 20) | -1.6 |  |  |  |

## l2: 22 of 32 metric x kind rows unchanged (eyes_to_bin, grid, rehearse, rehearse_s)
| metric | kind | A | B | change | won / lost | p | |
|---|---|---|---|---|---|---|---|
| rehearse | coke can | 8/14 57% [33-79] | 8/14 57% [33-79] | +0 pts | 2 / 2 | 1.0 |  |
| rehearse | rubiks cube | 6/14 43% [21-67] | 4/14 29% [12-55] | -14 pts | 0 / 2 | 0.5 |  |
| eyes_to_bin | coke can | 8/14 57% [33-79] | 8/14 57% [33-79] | +0 pts | 2 / 2 | 1.0 |  |
| eyes_to_bin | rubiks cube | 6/14 43% [21-67] | 4/14 29% [12-55] | -14 pts | 0 / 2 | 0.5 |  |
| rehearse_s | rubiks cube | med 5.6 (n 14) | med 3.8 (n 14) | -1.8 |  |  |  |
| rehearse_s | clear bottle | med 12.6 (n 8) | med 10.1 (n 8) | -2.5 |  |  |  |
| rehearse_s | paper cup | med 10.9 (n 11) | med 7.8 (n 11) | -3.1 |  |  |  |
| rehearse_s | yellow ball | med 13.1 (n 6) | med 10.7 (n 6) | -2.4 |  |  |  |
| rehearse_s | flashlight standing | med 10.7 (n 2) | med 8.8 (n 2) | -1.9 |  |  |  |
| rehearse_s | white ball | med 13.1 (n 2) | med 11.4 (n 2) | -1.7 |  |  |  |

## agree: 3 of 3 metric x kind rows unchanged (as_run)

## Flips (cases that changed)
- l2 rehearse coke can: lost L05_00:coke can, L05_sweep/look:coke can
- l2 rehearse coke can: won L10_00:coke can, L10_sweep/look:coke can
- l2 rehearse rubiks cube: lost L03_00:rubiks cube, L03_sweep/look:rubiks cube
- l2 eyes_to_bin coke can: lost L05_00:coke can, L05_sweep/look:coke can
- l2 eyes_to_bin coke can: won L10_00:coke can, L10_sweep/look:coke can
- l2 eyes_to_bin rubiks cube: lost L03_00:rubiks cube, L03_sweep/look:rubiks cube

**Worse beyond noise:** none
**Better beyond noise:** none
**Merge rule:** passes (no kind worse beyond noise)
