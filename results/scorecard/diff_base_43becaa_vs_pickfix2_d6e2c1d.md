# scorecard diff: base_43becaa -> pickfix2_d6e2c1d
A base_43becaa: state ad542f58b966+520efdb9, commit 6703f90; B pickfix2_d6e2c1d: state 86a8047a81cd+520efdb9, commit d6e2c1d
Counts: k/n rate [95 % Wilson]; flips paired by case (won = fail -> pass, lost = pass -> fail); p = exact McNemar on the flips; measurements: median, cases worse/better by more than the tolerance (sign test). Where the runs' case sets differ (quick vs full), both sides count only the shared cases.

## l1: 94 of 94 metric x kind rows unchanged (bin_1205, bin_seen, centre_mm, centre_mm_1205, cube_size_mm_1205, fit, found_1205, loaded, look_s, named, named_1130, offered, offered_1130, shape, size_mm, table, target_1205)

## l2: 14 of 32 metric x kind rows unchanged (eyes_to_bin, grid, rehearse, rehearse_s)
| metric | kind | A | B | change | won / lost | p | |
|---|---|---|---|---|---|---|---|
| rehearse | coke can | 19/40 48% [33-62] | 20/40 50% [35-65] | +2 pts | 4 / 3 | 1.0 |  |
| rehearse | clear bottle | 22/24 92% [74-98] | 19/24 79% [60-91] | -12 pts | 0 / 3 | 0.25 |  |
| rehearse | paper cup | 4/32 12% [5-28] | 6/32 19% [9-35] | +6 pts | 3 / 1 | 0.625 |  |
| rehearse | black sock | 4/18 22% [9-45] | 6/18 33% [16-56] | +11 pts | 2 / 0 | 0.5 |  |
| rehearse | yellow ball | 11/18 61% [39-80] | 15/18 83% [61-94] | +22 pts | 4 / 0 | 0.125 |  |
| eyes_to_bin | coke can | 19/42 45% [31-60] | 20/42 48% [33-62] | +2 pts | 4 / 3 | 1.0 |  |
| eyes_to_bin | clear bottle | 22/24 92% [74-98] | 19/24 79% [60-91] | -12 pts | 0 / 3 | 0.25 |  |
| eyes_to_bin | paper cup | 4/36 11% [4-25] | 6/36 17% [8-32] | +6 pts | 3 / 1 | 0.625 |  |
| eyes_to_bin | black sock | 4/18 22% [9-45] | 6/18 33% [16-56] | +11 pts | 2 / 0 | 0.5 |  |
| eyes_to_bin | yellow ball | 11/18 61% [39-80] | 15/18 83% [61-94] | +22 pts | 4 / 0 | 0.125 |  |
| rehearse_s | coke can | med 14.1 (n 40) | med 11.1 (n 40) | -3.0 |  |  |  |
| rehearse_s | rubiks cube | med 5.4 (n 38) | med 4.4 (n 38) | -1.0 |  |  |  |
| rehearse_s | clear bottle | med 9.6 (n 24) | med 8.6 (n 24) | -1.0 |  |  |  |
| rehearse_s | paper cup | med 18.4 (n 32) | med 11.2 (n 32) | -7.2 |  |  |  |
| rehearse_s | yellow ball | med 9.9 (n 18) | med 10.9 (n 18) | +1.0 |  |  |  |
| rehearse_s | flashlight standing | med 9.5 (n 6) | med 7.0 (n 6) | -2.5 |  |  |  |
| grid | coke can | 10/24 42% [24-61] | 8/24 33% [18-53] | -8 pts | 1 / 3 | 0.625 |  |
| grid | rubiks cube | 11/24 46% [28-65] | 13/24 54% [35-72] | +8 pts | 2 / 0 | 0.5 |  |

## agree: 5 of 6 metric x kind rows unchanged (as_run, current)
| metric | kind | A | B | change | won / lost | p | |
|---|---|---|---|---|---|---|---|
| current | can | 1/8 12% [2-47] | 3/8 38% [14-69] | +25 pts | 2 / 0 | 0.5 |  |

## Flips (cases that changed)
- l2 rehearse coke can: lost L03_02:coke can, L10_02:coke can, L10_04:coke can
- l2 rehearse coke can: won L05_01:coke can, L05_02:coke can, L05_04:coke can, L08_04:coke can
- l2 rehearse clear bottle: lost L07_01:clear bottle, L07_02:clear bottle, L07_03:clear bottle
- l2 rehearse paper cup: lost L10_sweep/look:paper cup
- l2 rehearse paper cup: won L05_02:paper cup, L05_03:paper cup, L05_sweep/look:paper cup
- l2 rehearse black sock: won L04_02:black sock, L04_04:black sock
- l2 rehearse yellow ball: won L04_00:yellow ball, L04_02:yellow ball, L04_03:yellow ball, L05_sweep/look:yellow ball
- l2 eyes_to_bin coke can: lost L03_02:coke can, L10_02:coke can, L10_04:coke can
- l2 eyes_to_bin coke can: won L05_01:coke can, L05_02:coke can, L05_04:coke can, L08_04:coke can
- l2 eyes_to_bin clear bottle: lost L07_01:clear bottle, L07_02:clear bottle, L07_03:clear bottle
- l2 eyes_to_bin paper cup: lost L10_sweep/look:paper cup
- l2 eyes_to_bin paper cup: won L05_02:paper cup, L05_03:paper cup, L05_sweep/look:paper cup
- l2 eyes_to_bin black sock: won L04_02:black sock, L04_04:black sock
- l2 eyes_to_bin yellow ball: won L04_00:yellow ball, L04_02:yellow ball, L04_03:yellow ball, L05_sweep/look:yellow ball
- l2 grid coke can: lost B6, C1, C6
- l2 grid coke can: won C3
- l2 grid rubiks cube: won B2, C2
- agree current can: won 20261201_111028_can_0, 20261201_114939_can_0

**Worse beyond noise:** none
**Better beyond noise:** none
**Merge rule:** passes (no kind worse beyond noise)
