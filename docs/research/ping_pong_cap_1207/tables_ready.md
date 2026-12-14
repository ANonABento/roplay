| cap rad/s | gentle: returned (3 x 30) | seeds | 10 seeds (min seed) | bound, same balls | DeepMind: returned | seeds | 10 seeds (min seed) | bound | faults | safety aborts (g / dm) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.75 | 31.1% (28/90) | 33 / 30 / 30 |  | 83.3% | 38.9% (35/90) | 33 / 43 / 40 |  | 80.0% | 0 | 2 / 0 |
| 1.5 | 68.9% (62/90) | 73 / 73 / 60 |  | 100.0% | 54.4% (49/90) | 53 / 60 / 50 |  | 98.9% | 0 | 13 / 10 |
| 2.0 | 72.2% (65/90) | 70 / 67 / 80 |  | 100.0% | 52.2% (47/90) | 47 / 60 / 50 |  | 97.8% | 0 | 12 / 11 |
| 3.0 | 67.8% (61/90) | 70 / 63 / 70 |  | 100.0% | 51.1% (46/90) | 63 / 53 / 37 |  | 100.0% | 0 | 18 / 20 |

| cap | peak joint speed (worst joint, share of URDF) | peak accel rad/s^2 | peak motor torque (worst joint, share of URDF effort) | torque-limit ticks | lag max / p99 mrad (vs 100 mrad tube) | paddle peak / contact median m/s |
|---|---|---|---|---|---|---|
| 0.75 | 0.78 rad/s j3 (22%) | 20 | 16.9 N*m j4 (48%) | 0 | 62 / 51 | 1.36 / 0 , 0 |
| 1.5 | 1.44 rad/s j3 (40%) | 36 | 21.4 N*m j4 (61%) | 0 | 111 / 95 | 2.69 / 1.78 , 1.61 |
| 2.0 | 1.91 rad/s j3 (53%) | 46 | 24.0 N*m j4 (68%) | 0 | 135 / 114 | 2.76 / 1.80 , 1.85 |
| 3.0 | 2.71 rad/s j4 (75%) | 66 | 29.3 N*m j4 (84%) | 0 | 185 / 156 | 3.69 / 1.89 , 1.91 |

| cap | braking 25 rad/s^2: stop time / blade travel max (p99) | 5 rad/s^2: stop time / blade travel max (p99) | stop poses breaking the gate (25 / 5) | farthest paddle corner from shoulder: play / after a 5 rad/s^2 stop | person-rule margin (1.1 m) |
|---|---|---|---|---|---|
| 0.75 | 31 ms / 1.6 (1.3) cm | 155 ms / 8.2 (6.7) cm | 0 / 0 ticks | 0.937 / 0.936 m | 16 cm |
| 1.5 | 58 ms / 6.3 (4.8) cm | 289 ms / 31.5 (24.5) cm | 0 / 0 ticks | 0.967 / 0.974 m | 13 cm |
| 2.0 | 76 ms / 8.3 (7.1) cm | 382 ms / 42.0 (35.3) cm | 0 / 0 ticks | 0.937 / 0.937 m | 16 cm |
| 3.0 | 112 ms / 13.8 (9.6) cm | 561 ms / 67.4 (48.7) cm | 0 / 1 ticks | 0.938 / 0.997 m | 10 cm |

| cap | shots | too_fast | out_of_reach | cap_bound | aborted | no_swing | missed | net_or_wide | returned |
|---|---|---|---|---|---|---|---|---|---|
| 0.75 | gentle | 1 | 0 | 10 | 2 | 19 | 6 | 24 | 28 |
| 0.75 | dm | 4 | 0 | 11 | 0 | 20 | 8 | 12 | 35 |
| 1.5 | gentle | 1 | 0 | 0 | 12 | 3 | 9 | 3 | 62 |
| 1.5 | dm | 6 | 0 | 1 | 10 | 5 | 10 | 9 | 49 |
| 2.0 | gentle | 3 | 0 | 0 | 9 | 5 | 5 | 3 | 65 |
| 2.0 | dm | 5 | 0 | 1 | 11 | 10 | 7 | 9 | 47 |
| 3.0 | gentle | 1 | 0 | 0 | 17 | 1 | 3 | 7 | 61 |
| 3.0 | dm | 10 | 0 | 0 | 19 | 4 | 6 | 5 | 46 |
