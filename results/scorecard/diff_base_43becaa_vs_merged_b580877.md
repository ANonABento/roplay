# scorecard diff: base_43becaa -> merged_b580877
A base_43becaa: state ad542f58b966+520efdb9, commit 6703f90; B merged_b580877: state 92af5c8f4bf7+520efdb9, commit b580877
Counts: k/n rate [95 % Wilson]; flips paired by case (won = fail -> pass, lost = pass -> fail); p = exact McNemar on the flips; measurements: median, cases worse/better by more than the tolerance (sign test). Where the runs' case sets differ (quick vs full), both sides count only the shared cases.

## l1: 67 of 94 metric x kind rows unchanged (bin_1205, bin_seen, centre_mm, centre_mm_1205, cube_size_mm_1205, fit, found_1205, loaded, look_s, named, named_1130, offered, offered_1130, shape, size_mm, table, target_1205)
| metric | kind | A | B | change | won / lost | p | |
|---|---|---|---|---|---|---|---|
| offered | coke can | 40/42 95% [84-99] | 42/42 100% [92-100] | +5 pts | 2 / 0 | 0.5 |  |
| offered | rubiks cube | 38/42 90% [78-96] | 42/42 100% [92-100] | +10 pts | 4 / 0 | 0.125 |  |
| named | coke can | 80/84 95% [88-98] | 84/84 100% [96-100] | +5 pts | 4 / 0 | 0.125 |  |
| named | rubiks cube | 76/84 90% [82-95] | 84/84 100% [96-100] | +10 pts | 8 / 0 | 0.0078 | BETTER |
| fit | coke can | 22/40 55% [40-69] | 28/40 70% [55-82] | +15 pts | 13 / 7 | 0.2632 |  |
| fit | rubiks cube | 34/38 90% [76-96] | 36/38 95% [83-98] | +5 pts | 2 / 0 | 0.5 |  |
| fit | paper cup | 12/32 38% [23-55] | 20/32 62% [45-77] | +25 pts | 8 / 0 | 0.0078 | BETTER |
| fit | clear bottle | 10/24 42% [24-61] | 21/24 88% [69-96] | +46 pts | 11 / 0 | 0.001 | BETTER |
| fit | yellow ball | 4/18 22% [9-45] | 14/18 78% [55-91] | +56 pts | 10 / 0 | 0.002 | BETTER |
| fit | flashlight standing | 0/6 0% [0-39] | 3/6 50% [19-81] | +50 pts | 3 / 0 | 0.25 |  |
| shape | coke can | 36/40 90% [77-96] | 40/40 100% [91-100] | +10 pts | 4 / 0 | 0.125 |  |
| shape | rubiks cube | 34/38 90% [76-96] | 36/38 95% [83-98] | +5 pts | 2 / 0 | 0.5 |  |
| shape | clear bottle | 23/24 96% [80-99] | 24/24 100% [86-100] | +4 pts | 1 / 0 | 1.0 |  |
| size_mm | coke can | med 4.8 (n 40) | med 4.2 (n 40) | -0.6 | 15 / 6 | 0.0784 |  |
| size_mm | rubiks cube | med 1.4 (n 38) | med 1.1 (n 38) | -0.3 | 2 / 0 | 0.5 |  |
| size_mm | paper cup | med 7.0 (n 32) | med 4.7 (n 32) | -2.3 | 11 / 2 | 0.0225 | BETTER |
| size_mm | clear bottle | med 5.8 (n 24) | med 3.3 (n 24) | -2.5 | 17 / 4 | 0.0072 | BETTER |
| size_mm | yellow ball | med 6.9 (n 18) | med 3.8 (n 18) | -3.1 | 12 / 0 | 0.0005 | BETTER |
| size_mm | flashlight standing | med 9.2 (n 6) | med 5.3 (n 6) | -3.9 | 6 / 0 | 0.0312 | BETTER |
| size_mm | white ball | med 3.2 (n 6) | med 1.5 (n 6) | -1.7 | 3 / 1 | 0.625 |  |
| centre_mm | coke can | med 9.2 (n 40) | med 7.5 (n 40) | -1.7 | 4 / 0 | 0.125 |  |
| centre_mm | rubiks cube | med 7.5 (n 38) | med 7.4 (n 38) | -0.1 | 2 / 0 | 0.5 |  |
| centre_mm | clear bottle | med 4.3 (n 24) | med 4.1 (n 24) | -0.2 | 1 / 0 | 1.0 |  |
| centre_mm | yellow ball | med 5.8 (n 18) | med 4.3 (n 18) | -1.5 | 0 / 0 | 1.0 |  |
| centre_mm | flashlight standing | med 11.5 (n 6) | med 9.8 (n 6) | -1.7 | 0 / 0 | 1.0 |  |
| centre_mm | white ball | med 2.7 (n 6) | med 3.1 (n 6) | +0.4 | 0 / 0 | 1.0 |  |
| cube_size_mm_1205 | cube | med 2.1 (n 38) | med 2.0 (n 38) | -0.1 | 2 / 0 | 0.5 |  |

## l2: 15 of 32 metric x kind rows unchanged (eyes_to_bin, grid, rehearse, rehearse_s)
| metric | kind | A | B | change | won / lost | p | |
|---|---|---|---|---|---|---|---|
| rehearse | coke can | 19/40 48% [33-62] | 22/40 55% [40-69] | +8 pts | 9 / 6 | 0.6072 |  |
| rehearse | clear bottle | 22/24 92% [74-98] | 24/24 100% [86-100] | +8 pts | 2 / 0 | 0.5 |  |
| rehearse | paper cup | 4/32 12% [5-28] | 7/32 22% [11-39] | +9 pts | 3 / 0 | 0.25 |  |
| rehearse | black sock | 4/18 22% [9-45] | 6/18 33% [16-56] | +11 pts | 2 / 0 | 0.5 |  |
| rehearse | yellow ball | 11/18 61% [39-80] | 18/18 100% [82-100] | +39 pts | 7 / 0 | 0.0156 | BETTER |
| eyes_to_bin | coke can | 19/42 45% [31-60] | 23/42 55% [40-69] | +10 pts | 10 / 6 | 0.4545 |  |
| eyes_to_bin | clear bottle | 22/24 92% [74-98] | 24/24 100% [86-100] | +8 pts | 2 / 0 | 0.5 |  |
| eyes_to_bin | paper cup | 4/36 11% [4-25] | 7/36 19% [10-35] | +8 pts | 3 / 0 | 0.25 |  |
| eyes_to_bin | black sock | 4/18 22% [9-45] | 6/18 33% [16-56] | +11 pts | 2 / 0 | 0.5 |  |
| eyes_to_bin | yellow ball | 11/18 61% [39-80] | 18/18 100% [82-100] | +39 pts | 7 / 0 | 0.0156 | BETTER |
| rehearse_s | rubiks cube | med 5.4 (n 38) | med 3.4 (n 38) | -2.0 |  |  |  |
| rehearse_s | clear bottle | med 9.6 (n 24) | med 7.3 (n 24) | -2.3 |  |  |  |
| rehearse_s | paper cup | med 18.4 (n 32) | med 13.6 (n 32) | -4.8 |  |  |  |
| rehearse_s | flashlight standing | med 9.5 (n 6) | med 6.4 (n 6) | -3.1 |  |  |  |
| rehearse_s | white ball | med 8.7 (n 6) | med 7.3 (n 6) | -1.4 |  |  |  |
| grid | coke can | 10/24 42% [24-61] | 8/24 33% [18-53] | -8 pts | 1 / 3 | 0.625 |  |
| grid | rubiks cube | 11/24 46% [28-65] | 13/24 54% [35-72] | +8 pts | 2 / 0 | 0.5 |  |

## agree: 5 of 6 metric x kind rows unchanged (as_run, current)
| metric | kind | A | B | change | won / lost | p | |
|---|---|---|---|---|---|---|---|
| current | can | 1/8 12% [2-47] | 3/8 38% [14-69] | +25 pts | 2 / 0 | 0.5 |  |

## Flips (cases that changed)
- l1 offered coke can: won L06_00:coke can, L06_03:coke can
- l1 offered rubiks cube: won L06_01:rubiks cube, L06_02:rubiks cube, L06_04:rubiks cube, L06_sweep/look:rubiks cube
- l1 named coke can: won L06_00:the coke can, L06_00:the red can, L06_03:the coke can, L06_03:the red can
- l1 named rubiks cube: won L06_01:the cube, L06_01:the rubik's cube, L06_02:the cube, L06_02:the rubik's cube, L06_04:the cube, L06_04:the rubik's cube, L06_sweep/look:the cube, L06_sweep/look:the rubik's cube
- l1 fit coke can: lost L05_00:coke can, L05_01:coke can, L05_02:coke can, L05_03:coke can, L05_sweep/look:coke can, L09b_00:coke can, L09b_sweep/look:coke can
- l1 fit coke can: won L01_01:coke can, L01_02:coke can, L01_03:coke can, L01_sweep/look:coke can, L06_01:coke can, L06_02:coke can, L06_04:coke can, L06_sweep/look:coke can ...
- l1 fit rubiks cube: won L06_00:rubiks cube, L06_03:rubiks cube
- l1 fit paper cup: won L06_00:paper cup, L06_02:paper cup, L06_sweep/look:paper cup, L09b_00:paper cup, L09b_02:paper cup, L09b_03:paper cup, L09b_04:paper cup, L09b_sweep/look:paper cup
- l1 fit clear bottle: won L07_00:clear bottle, L07_01:clear bottle, L07_02:clear bottle, L07_03:clear bottle, L07_04:clear bottle, L07_sweep/look:clear bottle, L08_00:clear bottle, L08_01:clear bottle ...
- l1 fit yellow ball: won L04_sweep/look:yellow ball, L05_00:yellow ball, L05_01:yellow ball, L05_03:yellow ball, L05_04:yellow ball, L08_01:yellow ball, L08_02:yellow ball, L08_03:yellow ball ...
- l1 fit flashlight standing: won L07_00:flashlight standing, L07_01:flashlight standing, L07_02:flashlight standing
- l1 shape coke can: won L06_01:coke can, L06_02:coke can, L06_04:coke can, L06_sweep/look:coke can
- l1 shape rubiks cube: won L06_00:rubiks cube, L06_03:rubiks cube
- l1 shape clear bottle: won L08_04:clear bottle
- l1 size_mm paper cup: lost L08_01:paper cup, L10_03:paper cup
- l1 size_mm paper cup: won L06_00:paper cup, L06_01:paper cup, L06_02:paper cup, L06_sweep/look:paper cup, L08_02:paper cup, L09b_00:paper cup, L09b_01:paper cup, L09b_02:paper cup ...
- l1 size_mm clear bottle: lost L03_00:clear bottle, L03_01:clear bottle, L03_02:clear bottle, L03_sweep/look:clear bottle
- l1 size_mm clear bottle: won L03_03:clear bottle, L03_04:clear bottle, L07_00:clear bottle, L07_01:clear bottle, L07_02:clear bottle, L07_03:clear bottle, L07_04:clear bottle, L07_sweep/look:clear bottle ...
- l1 size_mm yellow ball: won L04_01:yellow ball, L04_sweep/look:yellow ball, L05_00:yellow ball, L05_01:yellow ball, L05_03:yellow ball, L05_04:yellow ball, L08_00:yellow ball, L08_01:yellow ball ...
- l1 size_mm flashlight standing: won L07_00:flashlight standing, L07_01:flashlight standing, L07_02:flashlight standing, L07_03:flashlight standing, L07_04:flashlight standing, L07_sweep/look:flashlight standing
- l2 rehearse coke can: lost L03_04:coke can, L03_sweep/look:coke can, L09b_02:coke can, L10_02:coke can, L10_03:coke can, L10_04:coke can
- l2 rehearse coke can: won L05_01:coke can, L05_02:coke can, L05_04:coke can, L06_01:coke can, L06_02:coke can, L06_04:coke can, L06_sweep/look:coke can, L09b_01:coke can ...
- l2 rehearse clear bottle: won L07_00:clear bottle, L09b_01:clear bottle
- l2 rehearse paper cup: won L05_02:paper cup, L05_03:paper cup, L05_sweep/look:paper cup
- l2 rehearse black sock: won L04_02:black sock, L04_04:black sock
- l2 rehearse yellow ball: won L04_00:yellow ball, L04_02:yellow ball, L04_03:yellow ball, L05_04:yellow ball, L05_sweep/look:yellow ball, L08_04:yellow ball, L08_sweep/look:yellow ball
- l2 eyes_to_bin coke can: lost L03_04:coke can, L03_sweep/look:coke can, L09b_02:coke can, L10_02:coke can, L10_03:coke can, L10_04:coke can
- l2 eyes_to_bin coke can: won L05_01:coke can, L05_02:coke can, L05_04:coke can, L06_00:coke can, L06_01:coke can, L06_02:coke can, L06_04:coke can, L06_sweep/look:coke can ...
- l2 eyes_to_bin clear bottle: won L07_00:clear bottle, L09b_01:clear bottle
- l2 eyes_to_bin paper cup: won L05_02:paper cup, L05_03:paper cup, L05_sweep/look:paper cup
- l2 eyes_to_bin black sock: won L04_02:black sock, L04_04:black sock
- l2 eyes_to_bin yellow ball: won L04_00:yellow ball, L04_02:yellow ball, L04_03:yellow ball, L05_04:yellow ball, L05_sweep/look:yellow ball, L08_04:yellow ball, L08_sweep/look:yellow ball
- l2 grid coke can: lost B6, C1, C6
- l2 grid coke can: won C3
- l2 grid rubiks cube: won B2, C2
- agree current can: won 20261201_111028_can_0, 20261201_114939_can_0

**Worse beyond noise:** none
**Better beyond noise:** l1 named rubiks cube, l1 fit paper cup, l1 fit clear bottle, l1 fit yellow ball, l1 size_mm paper cup, l1 size_mm clear bottle, l1 size_mm yellow ball, l1 size_mm flashlight standing, l2 rehearse yellow ball, l2 eyes_to_bin yellow ball
**Merge rule:** passes (no kind worse beyond noise)
