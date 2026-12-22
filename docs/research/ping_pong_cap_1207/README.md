# Run 4 (2026-12-07): cap sweep data (twin only)

- `tables.md`, `summary.json`: today's stack (P2 configuration) at 0.3 ... 3.0 rad/s (`scripts/rally_cap_sweep.sh`, `rally_eval --diag`),
  built by `scripts/analysis/cap_sweep_table.py out/ping_pong/cap_1207`.
- `tables_ready.md`, `summary_ready.json`: the labelled per-cap retune (ready pose per cap, library from the P2 pose).
- `ready_c<cap>.json`: the per-cap ready poses (`scripts/analysis/lowcap_ready.py --cap <cap>`); 1.0 is run 2's
  `../ping_pong_run2_1206/ready_p2_c1.0.json`. Each passes the gate + position rules at load; their routes are not yet checked.
- `cap_study_summary.json`: the upper bound (`scripts/rally_cap_study.py`) with the P2 ready pose and the default one.
- Report: `docs/reports/PINGPONG_REPORT_CAP.md`.
