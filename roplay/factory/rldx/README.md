# RLDX-1.1 student: from teacher episodes to a LoRA fine-tune

Steps for the training laptop (the 5090). Dry-run status (2026-12-07, RLDX-1.1 v1.1.0 source, base
`RLWRLD/RLDX-1.1-PT-IMG`, both LoRAs, batch 1, 3 cameras at 192x320): RLDX's loader accepts the converted dataset
and `g2_config.py` as they are, and one training step runs on the 24 GB GPU (nvidia-smi peak 16,973 MiB compiled, 17,055 MiB
eager). See "Dry-run findings" at the end for what does not work yet (FFmpeg for torchcodec, host RAM at save).
Research notes: `docs/research/skill_factory_runner.md`, section "RLDX-1.1 student: dataset".

## 0. Record teacher episodes (Mac or laptop)
30 Hz and 192x320 for all three cameras match RLDX's recipes (16-step chunks at 30 Hz) and its image rule
(<= 65,536 px, multiples of 32) without any resize on their side:

```
python scripts/factory/teacher_episodes.py --out <ds> --episodes N --fps 30 --image-size 192x320 \
    --no-depth --no-shadows          # --no-shadows: ~2.5x faster images, less realistic
```
or, in a factory job, `stage_options.teacher`: `{"fps": 30, "image_size": "192x320", "depth": false, ...}`.
10 Hz / default-size datasets convert too (the converter fits the videos to 192x320), but then a 16-step chunk is
1.6 s of motion instead of their 0.53 s.

## 1. Convert
Where pyarrow is installed (the laptop's training venv):
```
python scripts/factory/episodes_to_lerobot21.py --src <ds> --out <lr21>/g2_pick \
    --holdout-seeds 20-29          # whole table seeds -> <lr21>/g2_pick_heldout (open-loop eval only)
```
Defaults: successful episodes only (`--success teacher`: the planner's own `ok`; `state`: the factory gate's
state check; `both`), 192x320 squash, videos copied when already that size, depth dropped. It runs the checker at
the end; exit 0 = written and clean. On a Mac without pyarrow: add `--parquet stage`, copy the folder over, then
```
python scripts/factory/episodes_to_lerobot21.py --finish-parquet <lr21>/g2_pick <lr21>/g2_pick_heldout
python scripts/factory/check_lerobot21.py <lr21>/g2_pick <lr21>/g2_pick_heldout
```
(`--finish-parquet` and the checker load `roplay/factory/episodes/lerobot21.py` by path: numpy + pyarrow + cv2
are enough, no other roplay dependency.)

Verified on the laptop: RLDX's pixi env (`~/Workspace/RLDX-v1.1.0/.pixi/envs/default/bin/python`) has numpy +
pyarrow + pandas + cv2, so `--finish-parquet` and the checker run there; RLDX's `LeRobotEpisodeLoader` reads the
result (meta/modality.json video entries `{"original_key": "observation.images.<cam>"}`, state / action
`{"start", "end"}`, `annotation: {"human.task_description": {"original_key": "task_index"}}`), keeps our
`meta/stats.json` (it only generates statistics a dataset lacks), and torchcodec decodes the copied OpenCV h264
videos.

## 2. The modality config
`roplay/factory/rldx/g2_config.py` (verified): video keys `head`, `wrist_left`, `wrist_right`; state and action
groups `left_arm`, `right_arm`, `grippers`, `waist`; language `annotation.human.task_description`; ABSOLUTE +
NON_EEF + DEFAULT for every action group; 16-step horizon. RLDX's API, as in their `rldx/configs/data/gr1_config.py`:
```
from rldx.configs.data.embodiment_configs import register_modality_config
from rldx.data.embodiment_tags import EmbodimentTag
from rldx.data.types import ActionConfig, ActionFormat, ActionRepresentation, ActionType, ModalityConfig
register_modality_config({"video": ModalityConfig(delta_indices=[0], modality_keys=[...]), "state": ...,
    "action": ModalityConfig(delta_indices=list(range(16)), modality_keys=[...], action_configs=[ActionConfig(
        rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT), ...]),
    "language": ModalityConfig(delta_indices=[0], modality_keys=["annotation.human.task_description"])},
    EmbodimentTag.GENERAL_EMBODIMENT)
```
`launch_train.py` executes the file given with `--modality-config-path` once (`load_modality_config_file`); the
registration must happen at import, and the tag must not be registered already (RLDX asserts). The base
checkpoint has no `general_embodiment` statistics or modality config of its own, so ours are used; its
`max_state_dim` / `max_action_dim` are 64 (we use 21) and its `action_horizon` is 16.

## 3. One-step dry run
`scripts/factory/rldx_dry_run.sh NAME MAX_STEPS BATCH [extra flags]` is the script that was run on the laptop
(as `~/roplay_agents/factory/code/run_dry.sh`). It keeps every write under `~/roplay_agents/factory` (output,
TMPDIR, torch.compile / triton / wandb / matplotlib caches; HF offline; no .pyc), polls GPU and RAM once a
second, and stops its own run when the machine's available RAM falls under 2.5 GB. The command inside:
```
torchrun --nproc_per_node=1 --master_port=29533 ~/Workspace/RLDX-v1.1.0/rldx/experiment/launch_train.py \
    --base-model-path RLWRLD/RLDX-1.1-PT-IMG \
    data:paths --data.paths <lr21>/g2_pick --data.embodiment-tag GENERAL_EMBODIMENT \
    --modality-config-path <code>/roplay/factory/rldx/g2_config.py \
    --video-length 1 \
    action-model-lora:on backbone-lora:on \
    --num-gpus 1 --global-batch-size 1 --max-steps 1 --dataloader-num-workers 1 \
    --save-only-model --no-resume-from-checkpoint \
    --output-dir <runs>/dryrun1 --experiment-name dryrun1 --save-steps 1
```
All flag names above are RLDX's (tyro: `TrainArgs` in `rldx/configs/training/cli.py`). The run directory is
`<output-dir>/<experiment-name>`. `--save-only-model` must come with `--no-resume-from-checkpoint`. With a LoRA
on, the matching tune flags (`--tune-top-llm-layers`, `--tune-diffusion-model`, ...) must not be given.
`--execution-backend eager` skips torch.compile (default `compile`: the first step took 57 s instead of 9 s, and
uses more host RAM while compiling). wandb is off unless `wandb:on`. Images: RLDX resizes to at most 65,536 px in
multiples of 32, so 192x320 passes through untouched (logged: `(192, 320) -> resize (192, 320) -> crop (192, 320)`).

## 4. LoRA fine-tune
NOT RUN YET. Same command with real `--max-steps` / `--global-batch-size` / `--save-steps` (RLDX's defaults: 30000
steps, batch 64, lr 1e-4, save every 1000, keep 5; their fine-tune examples use 60000 steps at batch 64-256 on 8
GPUs). On the laptop: batch 1 peaked at about 17.0 of 24.5 GB (nvidia-smi), so the batch will be small (use
`--gradient-accumulation-steps`); keep `--save-only-model --no-resume-from-checkpoint`, a low
`--save-total-limit` (13 GB per checkpoint, ~50 GB free disk), and free the host RAM first (see findings).

## 5. Back to the factory
The gate (`roplay/factory/gate.py`) runs a student through the registry in the twin. A RLDX student is a
`roplay_episodes/1` policy (`obs_format`), but today the gate builds frames at 10 Hz and the default image sizes:
a 30 Hz / 192x320 student needs the gate's recorder to take the dataset's fps and image size, and `run_policy` to
run a rate that does not divide the 100 Hz servo (30 Hz = 3.33 ticks per action). Both are open (see the research
doc).

## Dry-run findings (2026-12-07)
- Zero-range dims (q01 == q99: left arm, left gripper, waist in demo-table data): RLDX masks them
  (`rldx/data/utils.py`, `mask = ~np.isclose(high, low)`): the normalised value is 0, no division; unnormalising
  gives back the constant. Nothing to do on our side. The model still spends capacity predicting 13 constant
  dims, and a policy trained only on such data can never move them.
- torchcodec in RLDX's pixi env cannot load: the env ships no FFmpeg and the laptop's system FFmpeg 6 lacks
  libavdevice / libavfilter. Workaround used (no install): a folder of symlinks to the FFmpeg 7 libraries of
  another pixi env on the laptop (`~/Workspace/rd-rrc-release/.pixi/envs/crosshost/lib`) on `LD_LIBRARY_PATH`.
  The proper fix is the owner's: `sudo apt install ffmpeg` (libavdevice60, libavfilter9) or FFmpeg in the env.
- Host RAM, not VRAM, is the limit on the 30 GB laptop: loading the base takes ~14 GB of host RAM for minutes,
  and every checkpoint save (also the unconditional `trainer.save_model()` at the end of a run) copies the whole
  model to host RAM again (17+ GB resident). Next to the ping pong job (~19 GB) both dry runs finished their
  step and were then killed in the save (kernel OOM killer once, our own watchdog once): no checkpoint has been
  written yet, and LoRA runs save the whole model, not just adapters (`--save-only-model`: about 13 GB each).
  A real fine-tune needs the laptop to itself (or a 64 GB machine / an H100 node).
- Not yet measured: seconds per step over more than one step, the loss curve, batch sizes above 1.

## Open questions
- 30 Hz data and a 16-step chunk = 0.53 s of motion per chunk; whether that horizon suits G2 picks is untested.
- Dataset size: the dry-run set is 10 episodes / 10,253 frames; RLDX's recipes train 30k-60k steps at batch 64+.
- Serving: nothing here was tried with RLDX's inference server (`docs/inference_server.md`).
