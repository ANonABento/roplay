| config | gentle 1.0 | dm 1.0 | gentle 1.5 | dm 1.5 | gentle 2.0 | dm 2.0 | mean | lost (seed-runs) | fewest hits before lost | face error at hits, med / p90 (deg) | ready U | contact U | joint 7 range (rad) | joint 5 range (rad) | faults |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A_hold | 1.1 | 0.0 | 1.1 | 3.3 | 6.7 | 1.1 | 2.2 | 18 / 18 | 0 | 24.2-117.4 / 172.6 | 0.60-0.76 | 0.54-0.81 | 0.62 .. 1.50 | -0.33 .. 1.26 | 0 |
| B | 0.0 | 0.0 | 1.1 | 1.1 | 0.0 | 3.3 | 0.9 | 18 / 18 | 0 | 0.0-0.0 / 0.0 | 0.84-0.89 | 0.67-0.90 | -1.50 .. 1.00 | -2.30 .. 0.49 | 0 |
| B_hold | 5.6 | 2.2 | - | - | - | - | 3.9 | 6 / 6 | 0 | 0.0-0.0 / 0.1 | 1.04-1.04 | 0.71-0.72 | 0.52 .. 1.03 | -0.87 .. 0.49 | 0 |

Per cell (slip axes' max turn, deg; final total turn; reach margin m; motor torque / URDF max; wall s):

- `A_hold_dm_c1.0`: 0.0 % (seeds {'2': 0.0, '7': 0.0, '11': 0.0}), lost 3/3 (first at t 16.22 s), axes max {'y': 8162.608, 'z': 0.239, 'x': 0.335}, final turn max 1640.992, reach margin 0.113, tau/URDF max 0.625, wall 722.5 s
- `A_hold_dm_c1.5`: 3.3 % (seeds {'2': 0.0, '7': 0.033, '11': 0.067}), lost 3/3 (first at t 16.21 s), axes max {'y': 9746.797, 'z': 0.303, 'x': 5.0}, final turn max 9746.798, reach margin 0.041, tau/URDF max 0.83, wall 781.8 s
- `A_hold_dm_c2.0`: 1.1 % (seeds {'2': 0.0, '7': 0.033, '11': 0.0}), lost 3/3 (first at t 16.22 s), axes max {'y': 7625.254, 'z': 0.207, 'x': 5.0}, final turn max 4495.105, reach margin 0.023, tau/URDF max 0.917, wall 396.0 s
- `A_hold_gentle_c1.0`: 1.1 % (seeds {'2': 0.0, '7': 0.033, '11': 0.0}), lost 3/3 (first at t 16.22 s), axes max {'y': 8162.791, 'z': 0.116, 'x': 0.062}, final turn max 6390.668, reach margin 0.113, tau/URDF max 0.611, wall 812.9 s
- `A_hold_gentle_c1.5`: 1.1 % (seeds {'2': 0.0, '7': 0.0, '11': 0.033}), lost 3/3 (first at t 16.21 s), axes max {'y': 6344.818, 'z': 0.172, 'x': 5.0}, final turn max 6322.183, reach margin 0.041, tau/URDF max 0.81, wall 868.1 s
- `A_hold_gentle_c2.0`: 6.7 % (seeds {'2': 0.133, '7': 0.0, '11': 0.067}), lost 3/3 (first at t 16.22 s), axes max {'y': 7625.254, 'z': 0.263, 'x': 5.0}, final turn max 6705.603, reach margin 0.023, tau/URDF max 0.913, wall 908.0 s
- `B_dm_c1.0`: 0.0 % (seeds {'2': 0.0, '7': 0.0, '11': 0.0}), lost 3/3 (first at t 16.24 s), axes max {'y': 3067763.942, 'h': 0.816, 'yxh': 1.589}, final turn max 3067763.942, reach margin 0.016, tau/URDF max 0.732, wall 635.6 s
- `B_dm_c1.5`: 1.1 % (seeds {'2': 0.0, '7': 0.033, '11': 0.0}), lost 3/3 (first at t 16.24 s), axes max {'y': 3014986.015, 'h': 1.145, 'yxh': 5.0}, final turn max 3014986.015, reach margin 0.138, tau/URDF max 0.77, wall 638.9 s
- `B_dm_c2.0`: 3.3 % (seeds {'2': 0.0, '7': 0.067, '11': 0.033}), lost 3/3 (first at t 16.24 s), axes max {'y': 2007777.146, 'h': 0.698, 'yxh': 5.0}, final turn max 2007777.146, reach margin 0.107, tau/URDF max 0.889, wall 484.6 s
- `B_gentle_c1.0`: 0.0 % (seeds {'2': 0.0, '7': 0.0, '11': 0.0}), lost 3/3 (first at t 16.24 s), axes max {'y': 2932330.722, 'h': 0.635, 'yxh': 0.795}, final turn max 2932330.722, reach margin 0.016, tau/URDF max 0.659, wall 608.4 s
- `B_gentle_c1.5`: 1.1 % (seeds {'2': 0.033, '7': 0.0, '11': 0.0}), lost 3/3 (first at t 16.24 s), axes max {'y': 3093063.624, 'h': 1.003, 'yxh': 5.0}, final turn max 3093063.624, reach margin 0.043, tau/URDF max 0.855, wall 699.4 s
- `B_gentle_c2.0`: 0.0 % (seeds {'2': 0.0, '7': 0.0, '11': 0.0}), lost 3/3 (first at t 16.24 s), axes max {'y': 2117160.974, 'h': 1.139, 'yxh': 5.0}, final turn max 2117160.974, reach margin 0.055, tau/URDF max 0.902, wall 463.1 s
- `B_hold_dm_c1.0`: 2.2 % (seeds {'2': 0.033, '7': 0.0, '11': 0.033}), lost 3/3 (first at t 16.24 s), axes max {'y': 9405.777, 'h': 0.417, 'yxh': 3.734}, final turn max 6573.771, reach margin 0.111, tau/URDF max 0.649, wall 563.9 s
- `B_hold_gentle_c1.0`: 5.6 % (seeds {'2': 0.033, '7': 0.067, '11': 0.067}), lost 3/3 (first at t 16.24 s), axes max {'y': 9405.777, 'h': 0.311, 'yxh': 2.944}, final turn max 6274.957, reach margin 0.111, tau/URDF max 0.639, wall 548.1 s
