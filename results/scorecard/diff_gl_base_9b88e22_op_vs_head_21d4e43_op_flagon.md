# scorecard diff: gl_base_9b88e22_op -> gl_head_21d4e43_op_flagon
A gl_base_9b88e22_op: state 074dabab95ab+426d1a68+fresh1797892180, commit 9b88e22, quick; B gl_head_21d4e43_op_flagon: state ef1102b583ff+edb2c9d3+fresh1797896381, commit 21d4e439, quick
Counts: k/n rate [95 % Wilson]; flips paired by case (won = fail -> pass, lost = pass -> fail); p = exact McNemar on the flips; measurements: median, cases worse/better by more than the tolerance (sign test). Where the runs' case sets differ (quick vs full), both sides count only the shared cases.

## l2: 24 of 32 metric x kind rows unchanged (eyes_to_bin, grid, rehearse, rehearse_s)
| metric | kind | A | B | change | won / lost | p | |
|---|---|---|---|---|---|---|---|
| rehearse | coke can | 8/14 57% [33-79] | 8/14 57% [33-79] | +0 pts | 1 / 1 | 1.0 |  |
| eyes_to_bin | coke can | 8/14 57% [33-79] | 8/14 57% [33-79] | +0 pts | 1 / 1 | 1.0 |  |
| rehearse_s | coke can | med 13.8 (n 14) | med 12.3 (n 14) | -1.5 |  |  |  |
| rehearse_s | clear bottle | med 9.2 (n 8) | med 8.2 (n 8) | -1.0 |  |  |  |
| rehearse_s | yellow ball | med 9.3 (n 6) | med 7.5 (n 6) | -1.8 |  |  |  |
| rehearse_s | flashlight standing | med 11.1 (n 2) | med 7.9 (n 2) | -3.2 |  |  |  |
| rehearse_s | white ball | med 10.4 (n 2) | med 7.7 (n 2) | -2.7 |  |  |  |
| grid | coke can | 2/6 33% [10-70] | 1/6 17% [3-56] | -17 pts | 0 / 1 | 1.0 |  |

## agree: 3 of 3 metric x kind rows unchanged (as_run)

## Flips (cases that changed)
- l2 rehearse coke can: lost L05_sweep/look:coke can
- l2 rehearse coke can: won L10_00:coke can
- l2 eyes_to_bin coke can: lost L05_sweep/look:coke can
- l2 eyes_to_bin coke can: won L10_00:coke can
- l2 grid coke can: lost C3

**Worse beyond noise:** none
**Better beyond noise:** none
**Merge rule:** passes (no kind worse beyond noise)
