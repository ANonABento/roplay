# scorecard diff: deployed_b9e6104 -> redock_e60e372
A deployed_b9e6104: state feae1254a39e+da39a3ee, commit b9e6104, quick; B redock_e60e372: state 9ee9fdb4f5df+f542d521, commit e60e372, quick
Counts: k/n rate [95 % Wilson]; flips paired by case (won = fail -> pass, lost = pass -> fail); p = exact McNemar on the flips; measurements: median, cases worse/better by more than the tolerance (sign test). Where the runs' case sets differ (quick vs full), both sides count only the shared cases.

## l1: 67 of 68 metric x kind rows unchanged (bin_1205, bin_seen, centre_mm, centre_mm_1205, cube_size_mm_1205, fit, found_1205, loaded, look_s, named, offered, shape, size_mm, table, target_1205)
| metric | kind | A | B | change | won / lost | p | |
|---|---|---|---|---|---|---|---|
| look_s | (look) | med 18.2 (n 20) | med 20.2 (n 20) | +2.0 |  |  |  |

## l2: 30 of 32 metric x kind rows unchanged (eyes_to_bin, grid, rehearse, rehearse_s)
| metric | kind | A | B | change | won / lost | p | |
|---|---|---|---|---|---|---|---|
| rehearse_s | flashlight standing | med 16.9 (n 2) | med 14.2 (n 2) | -2.7 |  |  |  |
| rehearse_s | white ball | med 15.4 (n 2) | med 12.5 (n 2) | -2.9 |  |  |  |

## agree: 3 of 3 metric x kind rows unchanged (as_run)

## Flips (cases that changed)

**Worse beyond noise:** none
**Better beyond noise:** none
**Merge rule:** passes (no kind worse beyond noise)
