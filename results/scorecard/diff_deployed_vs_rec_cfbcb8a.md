# scorecard diff: deployed_b9e6104 -> rec_cfbcb8a
A deployed_b9e6104: state feae1254a39e+da39a3ee, commit b9e6104, quick; B rec_cfbcb8a: state 315b286a713b+9726f87a, commit cfbcb8a, quick
Counts: k/n rate [95 % Wilson]; flips paired by case (won = fail -> pass, lost = pass -> fail); p = exact McNemar on the flips; measurements: median, cases worse/better by more than the tolerance (sign test). Where the runs' case sets differ (quick vs full), both sides count only the shared cases.

## l1: 67 of 68 metric x kind rows unchanged (bin_1205, bin_seen, centre_mm, centre_mm_1205, cube_size_mm_1205, fit, found_1205, loaded, look_s, named, offered, shape, size_mm, table, target_1205)
| metric | kind | A | B | change | won / lost | p | |
|---|---|---|---|---|---|---|---|
| look_s | (look) | med 18.2 (n 20) | med 17.2 (n 20) | -1.0 |  |  |  |

## l2: 27 of 32 metric x kind rows unchanged (eyes_to_bin, grid, rehearse, rehearse_s)
| metric | kind | A | B | change | won / lost | p | |
|---|---|---|---|---|---|---|---|
| rehearse_s | coke can | med 21.3 (n 14) | med 23.4 (n 14) | +2.1 |  |  |  |
| rehearse_s | clear bottle | med 16.2 (n 8) | med 17.6 (n 8) | +1.4 |  |  |  |
| rehearse_s | paper cup | med 15.9 (n 11) | med 20.3 (n 11) | +4.4 |  |  |  |
| rehearse_s | black sock | med 21.5 (n 6) | med 18.6 (n 6) | -2.9 |  |  |  |
| rehearse_s | yellow ball | med 18.6 (n 6) | med 21.5 (n 6) | +2.9 |  |  |  |

## agree: 3 of 3 metric x kind rows unchanged (as_run)

## Flips (cases that changed)

**Worse beyond noise:** none
**Better beyond noise:** none
**Merge rule:** passes (no kind worse beyond noise)
