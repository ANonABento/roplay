Twin grip matrix (scripts/rally_pp6_grip_matrix.sh; 6 seeds x 30 balls per cell, acc 22, link limit 1.5, slip from the first ball),
as of 01:05 desktop time, 25 of 32 cells (desktop SSH then required Tailscale re-auth; the rest are still running in
~/roplay_agents/pp6_sim_grip/out/pp6_grip*, table: `.venv/bin/python scripts/analysis/grip_pp6_table.py out/pp6_grip`).

| config | cap | gentle | DM | mean | lost (seed-runs) | face err at hits med / worst p90 (deg) | pinch-axis turn, median final (deg) |
|---|---|---|---|---|---|---|---|
| Bsleeve_twin | 1.5 | 51.1 | - | 51.1 | 0 / 6 | 0.0 / 0.2 | 0.0 |
| Bsleeve_now | 1.0 | 11.7 | 13.9 | 12.8 | 0 / 12 | 1.1 / 4.5 | 1.7 |
| Bsleeve_now | 1.5 | 47.8 | 47.2 | 47.5 | 4 / 12 | 1.7 / 4.0 | 21.7 |
| Bbare_f1 | 1.5 | 1.1 | 5.0 | 3.0 | 12 / 12 | - (spins) | spins |
| Bflatcaps_f1 | 1.0 | 16.7 | 15.6 | 16.2 | 0 / 12 | 1.0 / 3.8 | 0.1 |
| Bflatcaps_f1 | 1.5 | 51.7 | 43.9 | 47.8 | 0 / 12 | 1.3 / 3.7 | 0.1 |
| Blipcaps | 1.0 | 13.9 | 17.2 | 15.6 | 0 / 12 | 1.2 / 4.4 | 2.0 |
| Blipcaps | 1.5 | 50.0 | 45.6 | 47.8 | 0 / 12 | 1.7 / 3.9 | 2.0 |
| Blipcaps_f1 | 1.5 | 48.9 | 41.7 | 45.3 | 0 / 12 | 1.5 / 4.2 | 2.0 |
| Block | 1.0 | 13.3 | 17.2 | 15.2 | 0 / 12 | 1.1 / 4.2 | 1.5 |
| Block | 1.5 | 48.3 | 43.9 | 46.1 | 0 / 12 | 1.8 / 4.1 | 1.5 |
| Xpweld (crosswise, welded) | 1.5 | 12.2 | 7.8 | 10.0 | 0 / - | - (welded) | - |
| Xpbare (crosswise, bare) | 1.5 | 0.6 | 0.0 | 0.3 | 12 / 12 | - (spins) | spins |

Crosswise ready pose (natural_ready, cap 1.5): Xp (tilt +90) puts the blade toward the midline (handle dir in base
(-0.12, 0.84, 0.53)), reach-in-time 0.27 (B sleeve 0.43), U 0.52 (B 0.89). Xm (tilt -90) hangs the blade below the hand.
Per-cell SE ~3.7 points (180 balls).
