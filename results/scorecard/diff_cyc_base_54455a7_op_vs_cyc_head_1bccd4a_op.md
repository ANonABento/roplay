# scorecard diff: cyc_base_54455a7_op -> cyc_head_1bccd4a_op
A cyc_base_54455a7_op: state 5b202c86cbef+da39a3ee, commit 54455a7, quick; B cyc_head_1bccd4a_op: state ccf1d45392bb+9726f87a, commit 1bccd4a, quick
Counts: k/n rate [95 % Wilson]; flips paired by case (won = fail -> pass, lost = pass -> fail); p = exact McNemar on the flips; measurements: median, cases worse/better by more than the tolerance (sign test). Where the runs' case sets differ (quick vs full), both sides count only the shared cases.

## l2: 31 of 32 metric x kind rows unchanged (eyes_to_bin, grid, rehearse, rehearse_s)
| metric | kind | A | B | change | won / lost | p | |
|---|---|---|---|---|---|---|---|
| rehearse_s | black sock | med 5.7 (n 6) | med 3.8 (n 6) | -1.9 |  |  |  |

## agree: 3 of 3 metric x kind rows unchanged (as_run)

## Flips (cases that changed)

**Worse beyond noise:** none
**Better beyond noise:** none
**Merge rule:** passes (no kind worse beyond noise)
