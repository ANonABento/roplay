# scorecard diff: gln_base_bfe70bf0_op -> gln_head_de92c72_op_flagon_looks
A gln_base_bfe70bf0_op: state 9e00c0a391dd+edb2c9d3+fresh1797898500, commit bfe70bf0, quick; B gln_head_de92c72_op_flagon_looks: state e53a52dbe5f5+edb2c9d3+fresh1797899264, commit e5bc0cd7, quick
Counts: k/n rate [95 % Wilson]; flips paired by case (won = fail -> pass, lost = pass -> fail); p = exact McNemar on the flips; measurements: median, cases worse/better by more than the tolerance (sign test). Where the runs' case sets differ (quick vs full), both sides count only the shared cases.

## l2: 27 of 32 metric x kind rows unchanged (eyes_to_bin, grid, rehearse, rehearse_s)
| metric | kind | A | B | change | won / lost | p | |
|---|---|---|---|---|---|---|---|
| rehearse | coke can | 8/14 57% [33-79] | 8/14 57% [33-79] | +0 pts | 1 / 1 | 1.0 |  |
| eyes_to_bin | coke can | 8/14 57% [33-79] | 8/14 57% [33-79] | +0 pts | 1 / 1 | 1.0 |  |
| rehearse_s | coke can | med 10.6 (n 14) | med 11.8 (n 14) | +1.2 |  |  |  |
| rehearse_s | rubiks cube | med 4.0 (n 14) | med 5.1 (n 14) | +1.1 |  |  |  |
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
