# Decider bake-off results

Raw results of every decider bake-off run (`scripts/bakeoff.py`, run on the Thor with
`scripts/thor_bakeoff.sh`). Write-up and decisions: `docs/plan.md`, Stage 2h.

- `<label>.json`: per-situation steps, per-episode results and the summary; `<label>-hard2.json` is a
  second hard-set pass (sampling noise); `<label>.log` is the run log.
- `<label>.loop_before` / `.loop_after`: the robot's control-loop counters and memory around the run.
- `queue_*.out`: the run queues. `invalid/`: runs that don't count (models that think regardless).
- `-r8` / `*-r8-p<n>`: round 8 (2026-12-10, Qwen4-35B-A3B + a Gemma llama.cpp control on that day's
  harness, both on :18091 beside the demo brain).
- Round suffixes: none = round 1, `-v2` harness fixes, `-v3` "<Who>:" cut, `-v4` stop strings,
  `-v5` Edge-LLM without stop strings. `-trt13` / `-trt16` = TensorRT Edge-LLM (TensorRT version),
  `-spec` = speculative decoding.
- Fast-food job only (`configs/roles/fast_food_counter.yaml`), fake robot, scripted customer.

Rebuild the table: `scripts/bakeoff_table.py`

| Run | Hard % | Hard pass 2 % | Calls % | Episodes % | Median s | p90 s | Token cap | Errors |
|---|---|---|---|---|---|---|---|---|
| thor-gemma-4-12b-it | 72.2 | 72.2 | 96.9 | 96.3 | 1.94 | 10.36 | 22 | 0 |
| thor-gemma-4-26b-a4b-it-v2 | 86.1 | 86.1 | 97.7 | 88.9 | 1.07 | 1.82 | 0 | 0 |
| thor-gemma-4-26b-a4b-it-v3 | 97.2 | 97.2 | 96.9 | 88.9 | 0.94 | 1.71 | 0 | 0 |
| thor-gemma-4-26b-a4b-it-v4 | 100.0 | 100.0 | 97.7 | 85.2 | 0.97 | 1.77 | 0 | 0 |
| thor-gemma-4-26b-a4b-it | 75.0 | 69.4 | 96.1 | 85.2 | 0.97 | 1.9 | 1 | 0 |
| thor-gemma-4-26b-a4b-nvfp4-spec-v5-trt13 | 97.2 | 97.2 | 97.7 | 88.9 | 0.46 | 0.94 | 0 | 0 |
| thor-inkling-2-mini-v4 | 16.7 | 16.7 | 55.8 | 22.2 | 11.05 | 11.7 | 68 | 0 |
| thor-nemotron-3-nano-30b-a3b-v2 | 52.8 | 52.8 | 76.0 | 40.7 | 0.93 | 1.3 | 0 | 0 |
| thor-qwen3-30b-a3b-instruct-2507-v2 | 77.8 | 80.6 | 92.2 | 81.5 | 0.72 | 1.25 | 0 | 0 |
| thor-qwen3-30b-a3b-instruct-2507 | 72.2 | 72.2 | 89.1 | 85.2 | 0.69 | 1.19 | 0 | 0 |
| thor-qwen3.5-4b-v2 | 83.3 | 77.8 | 96.9 | 88.9 | 0.84 | 1.4 | 0 | 0 |
| thor-qwen3.5-4b-v3 | 72.2 | 83.3 | 95.3 | 92.6 | 0.77 | 1.37 | 0 | 0 |
| thor-qwen3.5-4b | 66.7 | 63.9 | 96.9 | 81.5 | 0.75 | 1.2 | 0 | 0 |
| thor-qwen3.6-27b-spec-v2 | 94.4 | 97.2 | 96.1 | 92.6 | 3.87 | 5.98 | 0 | 0 |
| thor-qwen3.6-27b | 80.6 | 80.6 | 96.1 | 88.9 | 3.87 | 5.78 | 0 | 0 |
| thor-qwen3.6-35b-a3b-v2 | 75.0 | 80.6 | 94.6 | 81.5 | 1.06 | 1.57 | 0 | 0 |
| thor-qwen3.8-27b-nvfp4-spec-v5-trt16 | 97.2 | 97.2 | 93.0 | 88.9 | 1.02 | 2.18 | 0 | 0 |
| thor-qwen3.8-27b-v4 | 97.2 | 97.2 | 92.2 | 88.9 | 3.6 | 7.39 | 0 | 0 |
