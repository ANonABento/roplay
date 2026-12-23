# scorecard diff: ifport_base_c6658b4 -> ifport_head_b1335f9
A ifport_base_c6658b4: state 74fc3196fcbf+edb2c9d3, commit c6658b4d, quick; B ifport_head_b1335f9: state dccf54062049+edb2c9d3, commit b1335f95, quick
Counts: k/n rate [95 % Wilson]; flips paired by case (won = fail -> pass, lost = pass -> fail); p = exact McNemar on the flips; measurements: median, cases worse/better by more than the tolerance (sign test). Where the runs' case sets differ (quick vs full), both sides count only the shared cases.

## l1: 67 of 68 metric x kind rows unchanged (bin_1205, bin_seen, centre_mm, centre_mm_1205, cube_size_mm_1205, fit, found_1205, loaded, look_s, named, offered, shape, size_mm, table, target_1205)
| metric | kind | A | B | change | won / lost | p | |
|---|---|---|---|---|---|---|---|
| look_s | (look) | med 12.7 (n 20) | med 8.2 (n 20) | -4.5 |  |  |  |

## l2: 26 of 32 metric x kind rows unchanged (eyes_to_bin, grid, rehearse, rehearse_s)
| metric | kind | A | B | change | won / lost | p | |
|---|---|---|---|---|---|---|---|
| rehearse | coke can | 8/14 57% [33-79] | 8/14 57% [33-79] | +0 pts | 2 / 2 | 1.0 |  |
| rehearse | rubiks cube | 6/14 43% [21-67] | 4/14 29% [12-55] | -14 pts | 0 / 2 | 0.5 |  |
| eyes_to_bin | coke can | 8/14 57% [33-79] | 8/14 57% [33-79] | +0 pts | 2 / 2 | 1.0 |  |
| eyes_to_bin | rubiks cube | 6/14 43% [21-67] | 4/14 29% [12-55] | -14 pts | 0 / 2 | 0.5 |  |
| rehearse_s | coke can | med 7.9 (n 14) | med 9.3 (n 14) | +1.4 |  |  |  |
| rehearse_s | black sock | med 3.0 (n 6) | med 4.0 (n 6) | +1.0 |  |  |  |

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
