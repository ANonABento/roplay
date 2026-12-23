# CPU RallyTwin judge: natural_chain (run 5) planner vs + PPO stroke residual (twin only)

Made by scripts/warp/stroke_table.py from scripts/warp/stroke_eval.sh runs. Pooled numbers: results/warp/stroke_cpu_pooled.json.

## seeds 2 7 11 (the brief's eval)

| cap | shots | policy | balls | returns | clean returns | worst seed | faults | aborts | min table clear (m) | contact U | stroke U | residual strokes passed / strokes played |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1.0 | dm | base | 90 | 17.8% | 12.2% | 13% | 0 | 0 | 0.177 | 0.56 | 1.21 | - |
| 1.0 | dm | ppo2 | 90 | 31.1% | 21.1% | 23% | 0 | 0 | 0.174 | 0.60 | 1.12 | 61 / 37 |
| 1.0 | gentle | base | 90 | 16.7% | 15.6% | 10% | 0 | 0 | 0.170 | 0.56 | 1.25 | - |
| 1.0 | gentle | ppo2 | 90 | 17.8% | 14.4% | 13% | 0 | 0 | 0.170 | 0.61 | 1.11 | 77 / 29 |
| 2.0 | dm | base | 90 | 51.1% | 41.1% | 47% | 0 | 2 | 0.157 | 0.81 | 0.92 | - |
| 2.0 | dm | ppo2 | 90 | 50.0% | 45.6% | 47% | 0 | 2 | 0.164 | 0.84 | 0.92 | 382 / 60 |
| 2.0 | gentle | base | 90 | 52.2% | 47.8% | 47% | 0 | 1 | 0.173 | 0.92 | 0.91 | - |
| 2.0 | gentle | ppo2 | 90 | 58.9% | 56.7% | 57% | 0 | 2 | 0.170 | 0.82 | 0.91 | 401 / 70 |

## seeds 17 19 23 (ppo2 cap 2.0 gentle: seed 23 hung at ball 30, see the report; seeds 17 / 19 = 19/30 and 22/30 via seed_hang_check.py)

| cap | shots | policy | balls | returns | clean returns | worst seed | faults | aborts | min table clear (m) | contact U | stroke U | residual strokes passed / strokes played |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1.0 | dm | base | 90 | 13.3% | 8.9% | 3% | 0 | 0 | 0.181 | 0.56 | 1.19 | - |
| 1.0 | dm | ppo2 | 90 | 20.0% | 15.6% | 13% | 0 | 0 | 0.171 | 0.65 | 1.15 | 58 / 36 |
| 1.0 | gentle | base | 90 | 31.1% | 15.6% | 20% | 0 | 0 | 0.149 | 0.63 | 1.16 | - |
| 1.0 | gentle | ppo2 | 90 | 28.9% | 23.3% | 13% | 0 | 0 | 0.169 | 0.60 | 1.07 | 81 / 45 |
| 2.0 | dm | base | 90 | 52.2% | 46.7% | 43% | 0 | 1 | 0.172 | 0.82 | 0.92 | - |
| 2.0 | dm | ppo2 | 90 | 50.0% | 47.8% | 43% | 0 | 0 | 0.169 | 0.86 | 0.94 | 341 / 56 |
| 2.0 | gentle | base | 90 | 54.4% | 50.0% | 47% | 0 | 2 | 0.162 | 0.82 | 0.92 | - |

## seeds 29 31 37

| cap | shots | policy | balls | returns | clean returns | worst seed | faults | aborts | min table clear (m) | contact U | stroke U | residual strokes passed / strokes played |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1.0 | dm | base | 90 | 18.9% | 12.2% | 13% | 0 | 0 | 0.171 | 0.56 | 1.21 | - |
| 1.0 | dm | ppo2 | 90 | 26.7% | 15.6% | 17% | 0 | 0 | 0.167 | 0.65 | 1.17 | 65 / 31 |
