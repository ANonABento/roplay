# Ping pong run 2 (2026-12-06): data behind docs/reports/PINGPONG_REPORT_1206.md

- `ready_p2_c1.0.json` -- the P2 ready pose (`scripts/analysis/lowcap_ready.py`; `q` = arm joints). Use with
  `scripts/rally_eval.py --ready` / `scripts/rally_lowcap_safety.py --ready`.
- `matrix_summaries.json` -- the aggregate line of every P1 (`p1_1206/*`, block mode, 0.3 rad/s) and P2
  (`p2_1206/*`, low-cap mode; `c<cap>` in the name, caps above 0.3 are twin parameters) run, 3 seeds x 30.
- `safety_p2_c1.0.json` -- `rally_lowcap_safety.py --cap 1.0` with the P2 configuration.
- `ball_eye_eval_summaries.json` -- `ball_eye_eval.py d3 / seq` summaries (file names in `scripts/ball_eye_eval.py`).
- `ball_eye_trt.json` -- ONNX / TensorRT latency and agreement (`scripts/ball_eye_trt.py`).

Twin and synthetic data only; nothing here came from the robot.
